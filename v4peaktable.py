"""
build_fingerprint_db.py — Shazam-Style Acoustic Fingerprint Database Builder
=============================================================================
Reads every .mp3 (and other audio) from songdataraw/, computes a constellation
of spectral peaks, generates combinatorial hashes from peak pairs, and stores
everything in a persistent hash table on disk.

Algorithm (Avery Wang, 2003 — the original Shazam patent):
  1. Compute STFT spectrogram of the full song
  2. Find local energy maxima (peaks) in time-frequency space
  3. For each peak, pair it with every peak in a forward "target zone"
  4. Hash each pair as (freq1, freq2, delta_time) → compact integer
  5. Store: hash → list of (song_id, time_offset_of_anchor_peak)
  6. At query time: same hashes are looked up; the song whose hits show
     the most temporally COHERENT offsets wins

Output: shazam_db/
  ├── hashtable.pkl    ← dict: hash_int → [(song_id, t_anchor), ...]
  ├── song_index.json  ← song_id → song name / filename
  └── db_stats.json    ← build metadata

Install:
    pip install librosa numpy scipy tqdm soundfile

Usage:
    python build_fingerprint_db.py
    python build_fingerprint_db.py --fan-out 15 --min-amp -40
"""

import sys, json, pickle, hashlib, argparse, logging, time
import numpy as np
from pathlib import Path
from collections import defaultdict

missing = []
for pkg, imp in [("librosa","librosa"),("scipy","scipy"),("tqdm","tqdm"),("soundfile","soundfile")]:
    try: __import__(imp)
    except ImportError: missing.append(pkg)
if missing:
    sys.exit(f"\n❌  pip install {' '.join(missing)}\n")

import librosa
import numpy as np
from scipy.ndimage import maximum_filter, generate_binary_structure, iterate_structure
from tqdm import tqdm

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_DIR    = PROJECT_ROOT / "songhighlight"
DB_DIR       = PROJECT_ROOT / "peak_db"
HASHTABLE    = DB_DIR / "hashtable.pkl"
SONG_INDEX   = DB_DIR / "song_index.json"
DB_STATS     = DB_DIR / "db_stats.json"

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}

# ── STFT / spectrogram parameters ─────────────────────────────────────────────
SR          = 22050    # sample rate
N_FFT       = 4096     # FFT window  → frequency resolution ≈ 5.4 Hz/bin
HOP_LENGTH  = 512      # hop         → time resolution ≈ 23 ms/frame
N_MELS      = None     # use linear STFT, not mel (peaks are sharper)

# ── Peak picking parameters ────────────────────────────────────────────────────
PEAK_NEIGHBOURHOOD = 20   # neighbourhood size in both freq and time (frames/bins)
MIN_AMP_DB         = -40  # ignore peaks quieter than this (dB re: max)
MAX_PEAKS_PER_SEC  = 10   # cap peak density

# ── Hash pairing parameters ────────────────────────────────────────────────────
# Target zone: pairs anchor peak with peaks in [dt_min, dt_max] frames ahead
DT_MIN   = 2    # minimum time gap between anchor and partner (frames)
DT_MAX   = 200  # maximum time gap (≈ 4.6 seconds)
FAN_OUT  = 15   # max partners per anchor peak


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Spectrogram
# ─────────────────────────────────────────────────────────────────────────────

def compute_spectrogram(y: np.ndarray, sr: int = SR) -> tuple[np.ndarray, float]:
    """
    Returns (S_db, hop_duration_sec).
    S_db shape: (n_freqs, n_frames) in dB, amplitude spectrum.
    """
    S      = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
    S_db   = librosa.amplitude_to_db(S, ref=np.max)
    hop_t  = HOP_LENGTH / sr
    return S_db, hop_t


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Constellation — find local peak maxima
# ─────────────────────────────────────────────────────────────────────────────

def get_peaks(S_db: np.ndarray, min_amp_db: float = MIN_AMP_DB,
              neighbourhood: int = PEAK_NEIGHBOURHOOD) -> list[tuple[int, int]]:
    """
    Find (freq_bin, time_frame) pairs that are local maxima within a
    neighbourhood × neighbourhood window AND above the amplitude threshold.

    Returns list of (time_frame, freq_bin) tuples, sorted by time.
    """
    # Build a structuring element for the local max filter
    struct  = generate_binary_structure(2, 1)
    struct  = iterate_structure(struct, neighbourhood)

    # Local maximum: each point equals the max in its neighbourhood
    local_max = (maximum_filter(S_db, footprint=struct) == S_db)

    # Amplitude threshold
    above_thresh = S_db > min_amp_db

    # Background = pixels that are at the minimum of the spectrogram
    bg = (S_db == S_db.min())

    # Final peaks: local max AND above threshold AND not background
    peaks_mask = local_max & above_thresh & ~bg

    freq_idxs, time_idxs = np.where(peaks_mask)

    # Combine and sort by time
    peaks = sorted(zip(time_idxs.tolist(), freq_idxs.tolist()))
    return peaks


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 & 4: Generate hashes from peak pairs
# ─────────────────────────────────────────────────────────────────────────────

def generate_hashes(peaks: list[tuple[int, int]],
                    fan_out: int = FAN_OUT,
                    dt_min: int  = DT_MIN,
                    dt_max: int  = DT_MAX) -> list[tuple[int, int]]:
    """
    For each anchor peak, pair with up to fan_out peaks in the target zone
    [dt_min, dt_max] frames ahead.

    Hash = integer encoding of (freq_anchor, freq_partner, delta_time).
    This encoding is shift-invariant in time (only delta_t matters),
    and invariant to volume (uses frequency bins, not amplitudes).

    Returns list of (hash_value, t_anchor_frame).
    """
    hashes = []
    n      = len(peaks)

    for i, (t1, f1) in enumerate(peaks):
        partners_found = 0
        for j in range(i + 1, n):
            t2, f2 = peaks[j]
            dt     = t2 - t1

            if dt < dt_min:
                continue
            if dt > dt_max:
                break   # peaks are time-sorted, so no point continuing

            # Pack three values into one integer hash
            # Using bit-packing: freq1 (14 bits) | freq2 (14 bits) | dt (10 bits)
            # Max values: freq up to 16383, dt up to 1023 — well within STFT range
            h = (int(f1) << 24) | (int(f2) << 10) | int(min(dt, 1023))
            hashes.append((h, t1))

            partners_found += 1
            if partners_found >= fan_out:
                break

    return hashes


# ─────────────────────────────────────────────────────────────────────────────
# Step 5: Build database
# ─────────────────────────────────────────────────────────────────────────────

def fingerprint_file(path: Path,
                     fan_out: int    = FAN_OUT,
                     min_amp: float  = MIN_AMP_DB) -> list[tuple[int, int]]:
    """
    Load audio file, compute peaks, return list of (hash, t_frame).
    """
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    S_db, _ = compute_spectrogram(y, SR)
    peaks   = get_peaks(S_db, min_amp_db=min_amp)
    hashes  = generate_hashes(peaks, fan_out=fan_out)
    return hashes


def build_database(args):
    if not INPUT_DIR.exists():
        sys.exit(f"\n❌  {INPUT_DIR} not found.\n"
                 "    Place .mp3 files in songdataraw/")

    audio_files = sorted([
        f for f in INPUT_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in AUDIO_EXTS
    ])

    if not audio_files:
        sys.exit(f"\n❌  No audio files found in {INPUT_DIR}")

    log.info("Found %d audio files in %s", len(audio_files), INPUT_DIR)
    log.info("Parameters: fan_out=%d  dt=[%d,%d]  min_amp=%ddB  neighbourhood=%d",
             args.fan_out, DT_MIN, DT_MAX, args.min_amp, PEAK_NEIGHBOURHOOD)

    DB_DIR.mkdir(parents=True, exist_ok=True)

    # hash_table: hash_int → list of (song_id, t_anchor_frame)
    hash_table: dict[int, list[tuple[int, int]]] = defaultdict(list)
    song_index: dict[int, dict]                  = {}

    total_hashes = 0
    errors       = []
    t_start      = time.time()

    for song_id, path in enumerate(tqdm(audio_files, desc="Fingerprinting", unit="song")):
        try:
            hashes = fingerprint_file(path, fan_out=args.fan_out, min_amp=args.min_amp)

            for h, t_anchor in hashes:
                hash_table[h].append((song_id, t_anchor))

            total_hashes += len(hashes)

            song_index[song_id] = {
                "name":      path.stem,
                "filename":  path.name,
                "path":      str(path.relative_to(PROJECT_ROOT)),
                "n_hashes":  len(hashes),
            }

            tqdm.write(f"  ✔  {path.name:<45}  {len(hashes):>7,} hashes")

        except Exception as e:
            tqdm.write(f"  ✘  {path.name}: {e}")
            errors.append({"file": str(path), "error": str(e)})

    elapsed = time.time() - t_start

    # Convert defaultdict to regular dict for pickle
    hash_table = dict(hash_table)

    # Save
    log.info("Saving hash table (%d unique hashes) …", len(hash_table))
    with open(HASHTABLE, "wb") as f:
        pickle.dump(hash_table, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(SONG_INDEX, "w", encoding="utf-8") as f:
        json.dump(song_index, f, indent=2, ensure_ascii=False)

    stats = {
        "n_songs":          len(song_index),
        "n_unique_hashes":  len(hash_table),
        "total_hash_entries": total_hashes,
        "avg_hashes_per_song": total_hashes // max(len(song_index), 1),
        "fan_out":          args.fan_out,
        "min_amp_db":       args.min_amp,
        "sr":               SR,
        "n_fft":            N_FFT,
        "hop_length":       HOP_LENGTH,
        "dt_min":           DT_MIN,
        "dt_max":           DT_MAX,
        "neighbourhood":    PEAK_NEIGHBOURHOOD,
        "build_time_sec":   round(elapsed, 1),
        "errors":           errors,
    }
    with open(DB_STATS, "w") as f:
        json.dump(stats, f, indent=2)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*58}")
    print(f"  Songs fingerprinted : {len(song_index)}")
    print(f"  Unique hashes       : {len(hash_table):,}")
    print(f"  Total hash entries  : {total_hashes:,}")
    print(f"  Avg per song        : {total_hashes // max(len(song_index),1):,}")
    print(f"  DB size (hashtable) : {HASHTABLE.stat().st_size / 1024:.1f} KB")
    print(f"  Build time          : {elapsed:.1f}s")
    if errors:
        print(f"  Errors              : {len(errors)}")
    print(f"  Saved to            : {DB_DIR}")
    print(f"{'─'*58}\n")
    print("✔  Database built. Run shazam_query_gui.py to identify songs.\n")


def parse_args():
    p = argparse.ArgumentParser(
        description="Build Shazam-style acoustic fingerprint database.")
    p.add_argument("--fan-out",  type=int,   default=FAN_OUT,
                   help=f"Peak pairing fan-out (default: {FAN_OUT})")
    p.add_argument("--min-amp",  type=float, default=MIN_AMP_DB,
                   help=f"Minimum peak amplitude in dB (default: {MIN_AMP_DB})")
    return p.parse_args()


if __name__ == "__main__":
    build_database(parse_args())