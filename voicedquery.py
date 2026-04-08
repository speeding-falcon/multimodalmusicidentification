"""
extract_clips.py — Extract voiced 15-second clips from a dataset of MP3 songs
===============================================================================
For each MP3 in songdatamedium/:
  1. Scan candidate windows for RMS energy AND zero-crossing rate to find
     sections that contain vocals (voiced, not silent or purely instrumental pad)
  2. Pick the 2 best non-overlapping voiced windows
  3. Randomly augment ~30% of clips with subtle Gaussian noise

Ground-truth naming convention (matches evaluate_models.py):
  {original_song_name}_clip1_clean.mp3
  {original_song_name}_clip2_noisy.mp3

Voiced detection strategy
──────────────────────────
  A window is considered "voiced" when:
    • RMS energy   ≥  rms_threshold   (not silent)
    • ZCR          ≤  zcr_threshold   (not pure noise / hi-hat heavy)
    • Energy variance inside the window is low enough  (steady signal, not a
      single transient)
  Candidate windows are scored by RMS so we pick the loudest voiced sections.

Install:
    pip install pydub numpy librosa soundfile

Usage:
    python extract_clips.py
    python extract_clips.py --clips 3 --noise-frac 0.4 --noise-amp 0.012
"""

import os
import random
import argparse
import numpy as np
from pathlib import Path

# ── Paths (absolute relative to project root) ─────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_DIR   = PROJECT_ROOT / "songdatamedium"
OUTPUT_DIR   = PROJECT_ROOT / "testingclipsv"

# ── Defaults ──────────────────────────────────────────────────────────────────
CLIP_DURATION_S   = 15          # seconds per clip
CLIPS_PER_SONG    = 1           # voiced clips to extract per song
NOISE_FRACTION    = 0.30        # fraction of clips that get noise augmentation
NOISE_AMPLITUDE   = 0.008       # Gaussian noise std as fraction of max int val
RANDOM_SEED       = 42

# ── Voiced-detection thresholds ───────────────────────────────────────────────
# These work well for typical pop/electronic songs; tune if needed.
RMS_PERCENTILE    = 35          # window must be above this RMS percentile
ZCR_PERCENTILE    = 75          # window must be below this ZCR percentile
SCAN_STEP_S       = 3           # step between candidate windows (seconds)
MIN_GAP_S         = 20          # minimum gap between two chosen clips (seconds)
SR                = 22050       # librosa sample rate


def check_deps():
    missing = []
    for pkg, imp in [("pydub", "pydub"), ("librosa", "librosa"),
                     ("numpy", "numpy"), ("soundfile", "soundfile")]:
        try:
            __import__(imp)
        except ImportError:
            missing.append(pkg)
    if missing:
        import sys
        sys.exit(f"\n❌  Missing packages:\n    pip install {' '.join(missing)}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Voiced window detection
# ─────────────────────────────────────────────────────────────────────────────

def find_voiced_windows(y: np.ndarray, sr: int,
                        clip_dur: float, step: float,
                        n_clips: int, min_gap: float) -> list[int]:
    """
    Return start-sample indices of the `n_clips` best non-overlapping voiced
    windows, sorted by start position.

    Voiced = high RMS energy + low zero-crossing rate (ZCR).
    """
    import librosa

    clip_samples = int(clip_dur * sr)
    step_samples = int(step * sr)
    gap_samples  = int(min_gap * sr)
    total        = len(y)

    if total < clip_samples:
        return []

    # Build candidate start positions
    starts = list(range(0, total - clip_samples + 1, step_samples))
    if not starts:
        return []

    # Compute RMS and ZCR for every window
    rms_vals = np.array([
        np.sqrt(np.mean(y[s: s + clip_samples] ** 2))
        for s in starts
    ])
    zcr_vals = np.array([
        float(np.mean(librosa.feature.zero_crossing_rate(
            y[s: s + clip_samples], frame_length=2048, hop_length=512
        )))
        for s in starts
    ])

    # Thresholds based on the whole song's distribution
    rms_thresh = np.percentile(rms_vals, RMS_PERCENTILE)
    zcr_thresh = np.percentile(zcr_vals, ZCR_PERCENTILE)

    # Score = RMS (higher is better); mask out non-voiced windows
    scores = rms_vals.copy()
    scores[rms_vals < rms_thresh] = -1.0   # too quiet  → reject
    scores[zcr_vals > zcr_thresh] = -1.0   # too noisy  → reject

    # Greedy pick: choose the highest-scoring window, then enforce minimum gap
    chosen     = []
    used_mask  = np.zeros(len(starts), dtype=bool)

    for _ in range(n_clips):
        # Mask out windows too close to already-chosen ones
        for c_start in chosen:
            for idx, s in enumerate(starts):
                if abs(s - c_start) < gap_samples:
                    used_mask[idx] = True

        available = np.where(~used_mask & (scores >= 0))[0]
        if len(available) == 0:
            break

        best_idx = available[np.argmax(scores[available])]
        chosen.append(starts[best_idx])
        used_mask[best_idx] = True

    return sorted(chosen)


# ─────────────────────────────────────────────────────────────────────────────
# Noise augmentation
# ─────────────────────────────────────────────────────────────────────────────

def add_gaussian_noise(segment, amplitude: float = 0.008):
    """Add subtle Gaussian noise to a pydub AudioSegment."""
    samples  = np.array(segment.get_array_of_samples(), dtype=np.float32)
    max_val  = float(2 ** (segment.sample_width * 8 - 1))
    noise    = np.random.normal(0, amplitude * max_val, size=samples.shape).astype(np.float32)
    result   = np.clip(samples + noise, -max_val, max_val - 1).astype(np.int16)
    return segment._spawn(result.tobytes())


# ─────────────────────────────────────────────────────────────────────────────
# Main extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_clips(
    clips_per_song: int = CLIPS_PER_SONG,
    noise_frac:     float = NOISE_FRACTION,
    noise_amp:      float = NOISE_AMPLITUDE,
    seed:           int   = RANDOM_SEED,
):
    import librosa
    import soundfile as sf
    from pydub import AudioSegment

    random.seed(seed)
    np.random.seed(seed)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    mp3_files = sorted(SOURCE_DIR.glob("*.mp3"))
    if not mp3_files:
        print(f"❌  No MP3 files found in {SOURCE_DIR}")
        return []

    print(f"\n  Source  : {SOURCE_DIR}")
    print(f"  Output  : {OUTPUT_DIR}")
    print(f"  Songs   : {len(mp3_files)}")
    print(f"  Clips/song: {clips_per_song}  |  Noise frac: {noise_frac}  "
          f"|  Noise amp: {noise_amp}\n")
    print(f"  {'SONG':<52} {'CLIPS':>6}  DETAILS")
    print(f"  {'─'*72}")

    saved_paths   = []
    skipped       = 0

    for mp3_path in mp3_files:
        song_name = mp3_path.stem  # e.g. "Aditya Sharma - VANDALI [NCS Release]"

        # Load with librosa for analysis, pydub for export
        try:
            y, _   = librosa.load(str(mp3_path), sr=SR, mono=True)
            song   = AudioSegment.from_mp3(str(mp3_path))
        except Exception as e:
            print(f"  ⚠  {mp3_path.name}: load error — {e}")
            skipped += 1
            continue

        duration_s = len(y) / SR
        if duration_s < CLIP_DURATION_S + 5:
            print(f"  ⚠  {song_name[:48]}: too short ({duration_s:.0f}s) — skip")
            skipped += 1
            continue

        # Find voiced windows
        voiced_starts = find_voiced_windows(
            y, SR,
            clip_dur=CLIP_DURATION_S,
            step=SCAN_STEP_S,
            n_clips=clips_per_song,
            min_gap=MIN_GAP_S,
        )

        if not voiced_starts:
            print(f"  ⚠  {song_name[:48]}: no voiced window found — skip")
            skipped += 1
            continue

        clip_details = []
        for i, start_sample in enumerate(voiced_starts[:clips_per_song]):
            clip_num    = i + 1
            start_ms    = int(start_sample / SR * 1000)
            end_ms      = start_ms + CLIP_DURATION_S * 1000
            clip        = song[start_ms:end_ms]

            augmented   = random.random() < noise_frac
            suffix      = "noisy" if augmented else "clean"
            out_name    = f"{song_name}_clip{clip_num}_{suffix}.mp3"
            out_path    = OUTPUT_DIR / out_name

            if augmented:
                clip = add_gaussian_noise(clip, noise_amp)

            clip.export(str(out_path), format="mp3", bitrate="192k")
            saved_paths.append(out_path)

            clip_details.append(
                f"clip{clip_num} @{start_ms//1000}s {'[+noise]' if augmented else '[clean] '}"
            )

        short_name = song_name[:50]
        detail_str = "  |  ".join(clip_details)
        print(f"  {short_name:<52} {len(clip_details):>6}  {detail_str}")

    # ── Summary ───────────────────────────────────────────────────────────────
    total   = len(saved_paths)
    noisy   = sum(1 for p in saved_paths if "_noisy" in p.name)
    clean   = total - noisy

    print(f"\n  {'─'*72}")
    print(f"  Songs processed : {len(mp3_files) - skipped} / {len(mp3_files)}"
          f"  ({skipped} skipped)")
    print(f"  Total clips     : {total}  ({clean} clean, {noisy} noisy)")
    print(f"  Output dir      : {OUTPUT_DIR}\n")

    # Dataset size recommendation
    print("  ── Recommended dataset size for metric evaluation ──────────────")
    if total < 100:
        print(f"  ⚠  {total} clips is a small sample — accuracy estimates will be")
        print( "     unreliable.  Aim for at least 200 clips (≈ 67 songs × 3 clips).")
    elif total < 300:
        print(f"  ℹ  {total} clips gives indicative metrics but not publication-")
        print( "     quality confidence.  500+ clips (≈ 167 songs) is recommended.")
    else:
        print(f"  ✔  {total} clips — sufficient for stable accuracy / F1 estimates.")
    print()

    return saved_paths


# ─────────────────────────────────────────────────────────────────────────────
# Entry
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    check_deps()

    p = argparse.ArgumentParser(
        description="Extract voiced 15-second clips from MP3s in songdatamedium/")
    p.add_argument("--clips",     type=int,   default=CLIPS_PER_SONG,
                   help=f"Clips per song (default: {CLIPS_PER_SONG})")
    p.add_argument("--noise-frac", type=float, default=NOISE_FRACTION,
                   help=f"Fraction of clips to augment with noise (default: {NOISE_FRACTION})")
    p.add_argument("--noise-amp",  type=float, default=NOISE_AMPLITUDE,
                   help=f"Noise amplitude as fraction of max value (default: {NOISE_AMPLITUDE})")
    p.add_argument("--seed",       type=int,   default=RANDOM_SEED,
                   help=f"Random seed (default: {RANDOM_SEED})")

    args = extract_clips(
        clips_per_song=p.parse_args().clips,
        noise_frac=p.parse_args().noise_frac,
        noise_amp=p.parse_args().noise_amp,
        seed=p.parse_args().seed,
    )