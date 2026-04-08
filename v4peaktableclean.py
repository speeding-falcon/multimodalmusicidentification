import os
import sys
import json
import pickle
import argparse
import time
import numpy as np
from pathlib import Path
from collections import defaultdict

import librosa
from scipy.ndimage import maximum_filter, generate_binary_structure, iterate_structure
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "songdatamedium"
DB_DIR = BASE_DIR / "v4peak_db"

HASH_FILE = DB_DIR / "hashtable.pkl"
INDEX_FILE = DB_DIR / "song_index.json"
STATS_FILE = DB_DIR / "db_stats.json"

SUPPORTED = [".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"]

SR = 22050
FFT = 4096
HOP = 512

NEIGH = 20
MIN_DB = -40

TIME_MIN = 2
TIME_MAX = 200
FAN = 15


def get_spec(audio):
    spec = np.abs(librosa.stft(audio, n_fft=FFT, hop_length=HOP))
    spec_db = librosa.amplitude_to_db(spec, ref=np.max)
    return spec_db


def detect_peaks(spec):
    struct = generate_binary_structure(2, 1)
    struct = iterate_structure(struct, NEIGH)

    local = maximum_filter(spec, footprint=struct) == spec
    loud = spec > MIN_DB
    background = spec == spec.min()

    mask = local & loud & ~background

    f, t = np.where(mask)

    peaks = list(zip(t.tolist(), f.tolist()))
    peaks.sort()

    return peaks


def create_hashes(peaks, fan=FAN):
    hashes = []

    for i in range(len(peaks)):
        t1, f1 = peaks[i]

        count = 0

        for j in range(i + 1, len(peaks)):
            t2, f2 = peaks[j]

            dt = t2 - t1

            if dt < TIME_MIN:
                continue

            if dt > TIME_MAX:
                break

            h = (int(f1) << 24) | (int(f2) << 10) | int(min(dt, 1023))
            hashes.append((h, t1))

            count += 1
            if count >= fan:
                break

    return hashes


def process_file(path, fan, min_db):
    y, sr = librosa.load(str(path), sr=SR, mono=True)

    spec = get_spec(y)

    peaks = detect_peaks(spec)

    hashes = create_hashes(peaks, fan)

    return hashes


def build_db(args):

    if not INPUT_DIR.exists():
        print("input folder not found:", INPUT_DIR)
        sys.exit()

    files = []

    for f in INPUT_DIR.iterdir():
        if f.suffix.lower() in SUPPORTED:
            files.append(f)

    files.sort()

    if len(files) == 0:
        print("no audio files found")
        sys.exit()

    DB_DIR.mkdir(exist_ok=True)

    table = defaultdict(list)
    song_index = {}

    total = 0
    errors = []

    start = time.time()

    for sid, file in enumerate(tqdm(files)):

        try:
            hashes = process_file(file, args.fan_out, args.min_amp)

            for h, t in hashes:
                table[h].append((sid, t))

            total += len(hashes)

            song_index[sid] = {
                "name": file.stem,
                "file": file.name,
                "hashes": len(hashes)
            }

            tqdm.write(f"{file.name} -> {len(hashes)} hashes")

        except Exception as e:
            print("error:", file.name)
            errors.append(str(e))

    table = dict(table)

    with open(HASH_FILE, "wb") as f:
        pickle.dump(table, f)

    with open(INDEX_FILE, "w") as f:
        json.dump(song_index, f, indent=2)

    stats = {
        "songs": len(song_index),
        "unique_hashes": len(table),
        "total_hashes": total,
        "fan_out": args.fan_out,
        "min_db": args.min_amp,
        "build_time": round(time.time() - start, 1),
        "errors": errors
    }

    with open(STATS_FILE, "w") as f:
        json.dump(stats, f, indent=2)

    print("\nDatabase built")
    print("songs:", len(song_index))
    print("unique hashes:", len(table))
    print("total hashes:", total)


def parse():
    p = argparse.ArgumentParser()

    p.add_argument("--fan-out", type=int, default=FAN)
    p.add_argument("--min-amp", type=float, default=MIN_DB)

    return p.parse_args()


if __name__ == "__main__":
    args = parse()
    build_db(args)