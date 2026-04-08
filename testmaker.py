import os
import random
import numpy as np
from pydub import AudioSegment

# ── Paths (absolute relative to project root) ──────────────────────────────
PROJECT_ROOT  = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIR    = os.path.join(PROJECT_ROOT, "songdatamedium")
OUTPUT_DIR    = os.path.join(PROJECT_ROOT, "testingclips")

# ── Config ─────────────────────────────────────────────────────────────────
CLIP_DURATION_MS   = 15_000          # 15 seconds
NOISE_FRACTION     = 0.3             # 30 % of clips get noise augmentation
NOISE_AMPLITUDE    = 0.008           # subtle noise level (0.0 – 1.0)
CLIPS_PER_SONG     = 3               # how many clips to extract per song
RANDOM_SEED        = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

os.makedirs(OUTPUT_DIR, exist_ok=True)


def add_gaussian_noise(audio: AudioSegment, amplitude: float = 0.008) -> AudioSegment:
    """Overlay low-level Gaussian noise onto an AudioSegment."""
    samples   = np.array(audio.get_array_of_samples()).astype(np.float32)
    max_val   = float(2 ** (audio.sample_width * 8 - 1))
    noise     = np.random.normal(0, amplitude * max_val, size=samples.shape).astype(np.float32)
    augmented = np.clip(samples + noise, -max_val, max_val - 1).astype(np.int16)

    return audio._spawn(augmented.tobytes())


def extract_clips(source_dir: str, output_dir: str) -> list[str]:
    """Extract random 15-second clips from every MP3 in source_dir."""
    mp3_files  = [f for f in os.listdir(source_dir) if f.lower().endswith(".mp3")]
    saved_paths: list[str] = []

    print(f"Found {len(mp3_files)} songs → extracting {CLIPS_PER_SONG} clips each\n")

    for mp3_name in mp3_files:
        mp3_path = os.path.join(source_dir, mp3_name)
        song     = AudioSegment.from_mp3(mp3_path)
        song_ms  = len(song)

        if song_ms < CLIP_DURATION_MS:
            print(f"  [SKIP] {mp3_name}  — shorter than 15 s")
            continue

        base_name = os.path.splitext(mp3_name)[0]

        for i in range(CLIPS_PER_SONG):
            max_start = song_ms - CLIP_DURATION_MS
            start_ms  = random.randint(0, max_start)
            clip      = song[start_ms : start_ms + CLIP_DURATION_MS]

            augmented = random.random() < NOISE_FRACTION
            suffix    = "_noisy" if augmented else "_clean"
            out_name  = f"{base_name}_clip{i+1}{suffix}.mp3"
            out_path  = os.path.join(output_dir, out_name)

            if augmented:
                clip = add_gaussian_noise(clip, NOISE_AMPLITUDE)

            clip.export(out_path, format="mp3")
            saved_paths.append(out_path)
            print(f"  ✓  {out_name}  [{start_ms//1000}s – {(start_ms+CLIP_DURATION_MS)//1000}s]"
                  f"{'  ← +noise' if augmented else ''}")

    return saved_paths


if __name__ == "__main__":
    clips = extract_clips(SOURCE_DIR, OUTPUT_DIR)

    total       = len(clips)
    noisy_count = sum(1 for p in clips if "_noisy" in p)
    clean_count = total - noisy_count

    print(f"\n{'─'*50}")
    print(f"  Total clips saved : {total}")
    print(f"  Clean clips       : {clean_count}")
    print(f"  Noisy clips       : {noisy_count}")
    print(f"  Output folder     : {OUTPUT_DIR}")
    print(f"{'─'*50}")