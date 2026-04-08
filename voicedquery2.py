"""
extract_clips.py — Extract voiced 15-second clips from a dataset of MP3 songs
===============================================================================
For each MP3 in songdatamedium/:
  1. Scan candidate windows for RMS energy AND zero-crossing rate to find
     sections that contain vocals (voiced, not silent or purely instrumental pad)
  2. Transcribe each candidate window with Whisper (base model)
  3. Only keep the clip if Whisper transcribes MORE THAN 2 WORDS
  4. Stop once 2 valid (transcribed) clips have been collected for that song
  5. Randomly augment ~30% of clips with subtle Gaussian noise

Ground-truth naming convention (matches evaluate_models.py):
  {original_song_name}_clip1_clean.mp3
  {original_song_name}_clip2_noisy.mp3

Install:
    pip install pydub numpy librosa soundfile openai-whisper

Usage:
    python extract_clips.py
    python extract_clips.py --clips 2 --noise-frac 0.4 --noise-amp 0.012
"""

import os
import random
import argparse
import tempfile
import numpy as np
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_DIR   = PROJECT_ROOT / "songdatamedium"
OUTPUT_DIR   = PROJECT_ROOT / "testingclipsvoiced"

# ── Defaults ──────────────────────────────────────────────────────────────────
CLIP_DURATION_S   = 15
CLIPS_PER_SONG    = 2           # ← now 2
NOISE_FRACTION    = 0.30
NOISE_AMPLITUDE   = 0.008
RANDOM_SEED       = 42
MIN_WORDS         = 2           # Whisper must return MORE than this many words

# ── Voiced-detection thresholds ───────────────────────────────────────────────
RMS_PERCENTILE    = 35
ZCR_PERCENTILE    = 75
SCAN_STEP_S       = 3           # step between candidate windows (seconds)
MIN_GAP_S         = 20          # minimum gap between two chosen clips (seconds)
SR                = 22050


def check_deps():
    missing = []
    for pkg, imp in [
        ("pydub",          "pydub"),
        ("librosa",        "librosa"),
        ("numpy",          "numpy"),
        ("soundfile",      "soundfile"),
        ("openai-whisper", "whisper"),
    ]:
        try:
            __import__(imp)
        except ImportError:
            missing.append(pkg)
    if missing:
        import sys
        sys.exit(f"\n❌  Missing packages:\n    pip install {' '.join(missing)}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Voiced window detection  (unchanged from original)
# ─────────────────────────────────────────────────────────────────────────────

def get_all_candidate_windows(y: np.ndarray, sr: int,
                               clip_dur: float, step: float) -> list[tuple[int, float]]:
    """
    Return ALL candidate start-sample indices with their RMS scores,
    filtered to voiced windows (high RMS + low ZCR), sorted best-first.
    """
    import librosa

    clip_samples = int(clip_dur * sr)
    step_samples = int(step * sr)
    total        = len(y)

    if total < clip_samples:
        return []

    starts = list(range(0, total - clip_samples + 1, step_samples))
    if not starts:
        return []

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

    rms_thresh = np.percentile(rms_vals, RMS_PERCENTILE)
    zcr_thresh = np.percentile(zcr_vals, ZCR_PERCENTILE)

    candidates = []
    for idx, s in enumerate(starts):
        if rms_vals[idx] >= rms_thresh and zcr_vals[idx] <= zcr_thresh:
            candidates.append((s, float(rms_vals[idx])))

    # Sort by RMS descending — best voiced windows first
    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates


# ─────────────────────────────────────────────────────────────────────────────
# Whisper transcription check
# ─────────────────────────────────────────────────────────────────────────────

def transcribe_array(whisper_model, y: np.ndarray, sr: int) -> str:
    """
    Write a numpy float32 array to a temp WAV and transcribe with Whisper.
    Returns the transcribed text (stripped).
    """
    import soundfile as sf

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        sf.write(tmp_path, y, sr)
        result = whisper_model.transcribe(tmp_path, fp16=False)
        return result.get("text", "").strip()
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def has_enough_words(text: str, min_words: int = MIN_WORDS) -> bool:
    words = [w for w in text.split() if w.strip()]
    return len(words) > min_words


# ─────────────────────────────────────────────────────────────────────────────
# Noise augmentation
# ─────────────────────────────────────────────────────────────────────────────

def add_gaussian_noise(segment, amplitude: float = 0.008):
    samples  = np.array(segment.get_array_of_samples(), dtype=np.float32)
    max_val  = float(2 ** (segment.sample_width * 8 - 1))
    noise    = np.random.normal(0, amplitude * max_val, size=samples.shape).astype(np.float32)
    result   = np.clip(samples + noise, -max_val, max_val - 1).astype(np.int16)
    return segment._spawn(result.tobytes())


# ─────────────────────────────────────────────────────────────────────────────
# Main extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_clips(
    clips_per_song: int   = CLIPS_PER_SONG,
    noise_frac:     float = NOISE_FRACTION,
    noise_amp:      float = NOISE_AMPLITUDE,
    seed:           int   = RANDOM_SEED,
):
    import librosa
    import soundfile as sf
    import whisper
    from pydub import AudioSegment

    random.seed(seed)
    np.random.seed(seed)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    mp3_files = sorted(SOURCE_DIR.glob("*.mp3"))
    if not mp3_files:
        print(f"❌  No MP3 files found in {SOURCE_DIR}")
        return []

    print(f"\n  Source     : {SOURCE_DIR}")
    print(f"  Output     : {OUTPUT_DIR}")
    print(f"  Songs      : {len(mp3_files)}")
    print(f"  Clips/song : {clips_per_song}  |  Min words: >{MIN_WORDS}"
          f"  |  Noise frac: {noise_frac}  |  Noise amp: {noise_amp}")

    print("\n  Loading Whisper base model …", end=" ", flush=True)
    whisper_model = whisper.load_model("base")
    print("✔\n")

    print(f"  {'SONG':<50} {'SAVED':>5}  {'TRIED':>5}  DETAILS")
    print(f"  {'─'*80}")

    saved_paths = []
    skipped     = 0

    for mp3_path in mp3_files:
        song_name = mp3_path.stem

        try:
            y, _  = librosa.load(str(mp3_path), sr=SR, mono=True)
            song  = AudioSegment.from_mp3(str(mp3_path))
        except Exception as e:
            print(f"  ⚠  {mp3_path.name}: load error — {e}")
            skipped += 1
            continue

        duration_s = len(y) / SR
        if duration_s < CLIP_DURATION_S + 5:
            print(f"  ⚠  {song_name[:48]}: too short ({duration_s:.0f}s) — skip")
            skipped += 1
            continue

        # Get ALL scored voiced candidates (sorted best-first)
        candidates = get_all_candidate_windows(
            y, SR,
            clip_dur=CLIP_DURATION_S,
            step=SCAN_STEP_S,
        )

        if not candidates:
            print(f"  ⚠  {song_name[:48]}: no voiced windows — skip")
            skipped += 1
            continue

        # ── Greedily pick up to clips_per_song clips that pass Whisper filter ──
        clip_num       = 1
        clip_details   = []
        chosen_starts  = []   # track positions to enforce min gap
        tried          = 0

        gap_samples = int(MIN_GAP_S * SR)
        clip_samples = int(CLIP_DURATION_S * SR)

        for start_sample, rms_score in candidates:
            if clip_num > clips_per_song:
                break

            # Enforce minimum gap from already-chosen clips
            too_close = any(
                abs(start_sample - c) < gap_samples
                for c in chosen_starts
            )
            if too_close:
                continue

            tried += 1

            # Extract numpy window for Whisper
            end_sample = start_sample + clip_samples
            clip_y     = y[start_sample:end_sample]

            # Transcribe
            text = transcribe_array(whisper_model, clip_y, SR)
            words = [w for w in text.split() if w.strip()]

            start_s = start_sample // SR

            if not has_enough_words(text):
                clip_details.append(
                    f"@{start_s}s REJECTED ({len(words)}w: '{text[:30]}')"
                )
                continue

            # ── Passed — export ──────────────────────────────────────────────
            augmented = random.random() < noise_frac
            suffix    = "noisy" if augmented else "clean"
            out_name  = f"{song_name}_clip{clip_num}_{suffix}.mp3"
            out_path  = OUTPUT_DIR / out_name

            start_ms = int(start_sample / SR * 1000)
            end_ms   = start_ms + CLIP_DURATION_S * 1000
            pydub_clip = song[start_ms:end_ms]

            if augmented:
                pydub_clip = add_gaussian_noise(pydub_clip, noise_amp)

            pydub_clip.export(str(out_path), format="mp3", bitrate="192k")
            saved_paths.append(out_path)
            chosen_starts.append(start_sample)

            clip_details.append(
                f"clip{clip_num} @{start_s}s {len(words)}w "
                f"{'[+noise]' if augmented else '[clean] '}"
            )
            clip_num += 1

        short_name  = song_name[:50]
        detail_str  = "  |  ".join(clip_details) if clip_details else "no valid clips"
        saved_count = clip_num - 1
        print(f"  {short_name:<50} {saved_count:>5}  {tried:>5}  {detail_str}")

    # ── Summary ───────────────────────────────────────────────────────────────
    total = len(saved_paths)
    noisy = sum(1 for p in saved_paths if "_noisy" in p.name)
    clean = total - noisy

    print(f"\n  {'─'*80}")
    print(f"  Songs processed : {len(mp3_files) - skipped} / {len(mp3_files)}"
          f"  ({skipped} skipped)")
    print(f"  Total clips     : {total}  ({clean} clean, {noisy} noisy)")
    print(f"  Output dir      : {OUTPUT_DIR}\n")

    if total < 100:
        print(f"  ⚠  {total} clips is a small sample — consider adding more songs.")
    elif total < 300:
        print(f"  ℹ  {total} clips — indicative metrics; 500+ is recommended.")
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
        description="Extract voiced 15-second clips with Whisper word-count filter")
    p.add_argument("--clips",      type=int,   default=CLIPS_PER_SONG,
                   help=f"Max valid clips per song (default: {CLIPS_PER_SONG})")
    p.add_argument("--noise-frac", type=float, default=NOISE_FRACTION,
                   help=f"Fraction of clips to augment with noise (default: {NOISE_FRACTION})")
    p.add_argument("--noise-amp",  type=float, default=NOISE_AMPLITUDE,
                   help=f"Noise amplitude as fraction of max value (default: {NOISE_AMPLITUDE})")
    p.add_argument("--seed",       type=int,   default=RANDOM_SEED,
                   help=f"Random seed (default: {RANDOM_SEED})")

    args = p.parse_args()
    extract_clips(
        clips_per_song=args.clips,
        noise_frac=args.noise_frac,
        noise_amp=args.noise_amp,
        seed=args.seed,
    )