import sys
import json
import pickle
import argparse
import logging
import time
import numpy as np
from pathlib import Path
from collections import defaultdict

missing_packages = []
for package, import_name in [("librosa", "librosa"), ("scipy", "scipy"), ("tqdm", "tqdm"), ("soundfile", "soundfile")]:
    try:
        __import__(import_name)
    except ImportError:
        missing_packages.append(package)

if missing_packages:
    sys.exit(f"please install these first: pip install {' '.join(missing_packages)}")

import librosa
from scipy.ndimage import maximum_filter, generate_binary_structure, iterate_structure
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

BASE_DIR   = Path(__file__).resolve().parent
INPUT_DIR  = BASE_DIR / "songdatamedium"
DB_DIR     = BASE_DIR / "peak_db"
HASH_FILE  = DB_DIR / "hashtable.pkl"
INDEX_FILE = DB_DIR / "song_index.json"
STATS_FILE = DB_DIR / "db_stats.json"

SUPPORTED_FORMATS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}

SAMPLE_RATE    = 22050
FFT_SIZE       = 4096
HOP            = 512
NEIGHBORHOOD   = 20
MIN_DB         = -40
MAX_PEAKS_SEC  = 10
TIME_MIN       = 2
TIME_MAX       = 200
FAN_OUT        = 15


def get_spectrogram(audio, sr=SAMPLE_RATE):
    stft_result = np.abs(librosa.stft(audio, n_fft=FFT_SIZE, hop_length=HOP))
    spec_db = librosa.amplitude_to_db(stft_result, ref=np.max)
    hop_time = HOP / sr
    return spec_db, hop_time


def find_peaks(spec_db, min_db=MIN_DB, neighborhood=NEIGHBORHOOD):
    structure = generate_binary_structure(2, 1)
    structure = iterate_structure(structure, neighborhood)

    is_local_max = (maximum_filter(spec_db, footprint=structure) == spec_db)
    is_loud_enough = spec_db > min_db
    is_background = (spec_db == spec_db.min())

    peak_mask = is_local_max & is_loud_enough & ~is_background
    freq_bins, time_frames = np.where(peak_mask)

    all_peaks = sorted(zip(time_frames.tolist(), freq_bins.tolist()))
    return all_peaks


def make_hashes(peaks, fan_out=FAN_OUT, time_min=TIME_MIN, time_max=TIME_MAX):
    hash_list = []
    total_peaks = len(peaks)

    for i, (t1, f1) in enumerate(peaks):
        found = 0
        for j in range(i + 1, total_peaks):
            t2, f2 = peaks[j]
            dt = t2 - t1

            if dt < time_min:
                continue
            if dt > time_max:
                break

            hash_val = (int(f1) << 24) | (int(f2) << 10) | int(min(dt, 1023))
            hash_list.append((hash_val, t1))

            found += 1
            if found >= fan_out:
                break

    return hash_list


def process_audio_file(filepath, fan_out=FAN_OUT, min_db=MIN_DB):
    audio, _ = librosa.load(str(filepath), sr=SAMPLE_RATE, mono=True)
    spec, _ = get_spectrogram(audio, SAMPLE_RATE)
    peaks = find_peaks(spec, min_db=min_db)
    hashes = make_hashes(peaks, fan_out=fan_out)
    return hashes


def build_database(args):
    if not INPUT_DIR.exists():
        sys.exit(f"couldn't find the folder: {INPUT_DIR}\nmake sure you put your audio files in songhighlight/")

    audio_files = sorted([
        f for f in INPUT_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_FORMATS
    ])

    if not audio_files:
        sys.exit(f"no audio files found in {INPUT_DIR}")

    log.info("found %d songs in %s", len(audio_files), INPUT_DIR)

    DB_DIR.mkdir(parents=True, exist_ok=True)

    hash_table = defaultdict(list)
    song_index = {}
    total_hashes = 0
    error_list = []
    start_time = time.time()

    for song_id, filepath in enumerate(tqdm(audio_files, desc="processing songs", unit="song")):
        try:
            hashes = process_audio_file(filepath, fan_out=args.fan_out, min_db=args.min_amp)

            for h, t in hashes:
                hash_table[h].append((song_id, t))

            total_hashes += len(hashes)

            song_index[song_id] = {
                "name": filepath.stem,
                "filename": filepath.name,
                "path": str(filepath.relative_to(BASE_DIR)),
                "n_hashes": len(hashes),
            }

            tqdm.write(f"done: {filepath.name:<45} {len(hashes):>7,} hashes")

        except Exception as err:
            tqdm.write(f"failed on {filepath.name}: {err}")
            error_list.append({"file": str(filepath), "error": str(err)})

    time_taken = time.time() - start_time
    hash_table = dict(hash_table)

    log.info("saving everything now...")

    with open(HASH_FILE, "wb") as f:
        pickle.dump(hash_table, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(song_index, f, indent=2, ensure_ascii=False)

    stats = {
        "n_songs": len(song_index),
        "unique_hashes": len(hash_table),
        "total_entries": total_hashes,
        "avg_per_song": total_hashes // max(len(song_index), 1),
        "fan_out": args.fan_out,
        "min_amp_db": args.min_amp,
        "sample_rate": SAMPLE_RATE,
        "fft_size": FFT_SIZE,
        "hop_length": HOP,
        "time_min": TIME_MIN,
        "time_max": TIME_MAX,
        "neighborhood": NEIGHBORHOOD,
        "build_time_sec": round(time_taken, 1),
        "errors": error_list,
    }

    with open(STATS_FILE, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n{'─' * 50}")
    print(f"songs done     : {len(song_index)}")
    print(f"unique hashes  : {len(hash_table):,}")
    print(f"total entries  : {total_hashes:,}")
    print(f"avg per song   : {total_hashes // max(len(song_index), 1):,}")
    print(f"db file size   : {HASH_FILE.stat().st_size / 1024:.1f} KB")
    print(f"time taken     : {time_taken:.1f}s")
    if error_list:
        print(f"errors         : {len(error_list)}")
    print(f"saved to       : {DB_DIR}")
    print(f"{'─' * 50}\n")
    print("all done! you can now run the query script to test it\n")


def parse_args():
    parser = argparse.ArgumentParser(description="builds the fingerprint database for song matching")
    parser.add_argument("--fan-out", type=int, default=FAN_OUT, help=f"how many pairs per peak (default {FAN_OUT})")
    parser.add_argument("--min-amp", type=float, default=MIN_DB, help=f"minimum peak loudness in dB (default {MIN_DB})")
    return parser.parse_args()


if __name__ == "__main__":
    build_database(parse_args())