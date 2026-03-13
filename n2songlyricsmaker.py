import os
import sys
import csv
import time
import logging
import argparse
from pathlib import Path
from datetime import datetime, timedelta

# ── Dependency checks ─────────────────────────────────────────────────────────
missing = []
try:
    import whisper
except ImportError:
    missing.append("openai-whisper")
try:
    from tqdm import tqdm
except ImportError:
    missing.append("tqdm")
try:
    from mutagen import File as MutagenFile
except ImportError:
    missing.append("mutagen")

if missing:
    sys.exit(
        f"\n❌  Missing packages: {', '.join(missing)}\n"
        f"    Run:  pip install {' '.join(missing)}\n"
        f"    Also ensure ffmpeg is installed on your system.\n"
    )

# ── Project root (PyCharm-safe: always resolves to the script's directory) ────
PROJECT_ROOT = Path(__file__).resolve().parent

INPUT_DIR    = PROJECT_ROOT / "songdatamedium"
OUTPUT_DIR   = PROJECT_ROOT / "songlyrics"
LYRICS_DIR   = OUTPUT_DIR / "lyrics"
METADATA_CSV = OUTPUT_DIR / "lyricsmetadata.csv"

SUPPORTED_EXTENSIONS = {
    ".mp3", ".wav", ".flac", ".ogg", ".m4a",
    ".mp4", ".wma", ".aiff", ".aac", ".opus"
}

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Metadata helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_audio_metadata(path: Path) -> dict:
    """Read available metadata tags from audio file (best-effort)."""
    meta = {
        "title":    path.stem,
        "artist":   "Unknown",
        "album":    "Unknown",
        "genre":    "Unknown",
        "year":     "Unknown",
        "duration": "Unknown",
    }
    try:
        audio = MutagenFile(path, easy=True)
        if audio:
            meta["title"]  = audio.get("title",  [path.stem])[0]
            meta["artist"] = audio.get("artist", ["Unknown"])[0]
            meta["album"]  = audio.get("album",  ["Unknown"])[0]
            meta["genre"]  = audio.get("genre",  ["Unknown"])[0]
            meta["year"]   = audio.get("date",   ["Unknown"])[0]
            if hasattr(audio, "info") and hasattr(audio.info, "length"):
                secs = int(audio.info.length)
                meta["duration"] = str(timedelta(seconds=secs))
    except Exception:
        pass
    return meta


# ─────────────────────────────────────────────────────────────────────────────
# Transcription
# ─────────────────────────────────────────────────────────────────────────────

def transcribe(audio_path: Path, model, language: str | None) -> dict:
    """
    Run Whisper transcription on the audio file.
    Returns the full Whisper result dict (text, segments, language, etc.).
    """
    kwargs = {}
    if language:
        kwargs["language"] = language
    result = model.transcribe(str(audio_path), **kwargs)
    return result


def format_lyrics(result: dict) -> str:
    """
    Build a clean lyrics string from Whisper segments.
    Each segment = one line, preserving natural phrasing breaks.
    """
    lines = []
    for seg in result.get("segments", []):
        line = seg["text"].strip()
        if line:
            lines.append(line)
    return "\n".join(lines) if lines else result.get("text", "").strip()


def format_timestamped_lyrics(result: dict) -> str:
    """Build lyrics with [MM:SS] timestamps — useful for karaoke-style review."""
    lines = []
    for seg in result.get("segments", []):
        text = seg["text"].strip()
        if text:
            start = int(seg["start"])
            mm, ss = divmod(start, 60)
            lines.append(f"[{mm:02d}:{ss:02d}]  {text}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# File I/O
# ─────────────────────────────────────────────────────────────────────────────

def save_lyrics_file(song_path: Path, meta: dict, result: dict) -> Path:
    """Write a structured .txt file with header + clean lyrics + timestamped lyrics."""
    safe_stem = "".join(
        c if (c.isalnum() or c in " _-") else "_"
        for c in song_path.stem
    ).strip()
    out_path = LYRICS_DIR / f"{safe_stem}.txt"

    # Handle filename collisions
    counter = 1
    while out_path.exists():
        out_path = LYRICS_DIR / f"{safe_stem}_{counter}.txt"
        counter += 1

    clean_lyrics       = format_lyrics(result)
    timestamped_lyrics = format_timestamped_lyrics(result)
    sep = "=" * 60

    content = (
        f"{sep}\n"
        f"  TITLE    : {meta['title']}\n"
        f"  ARTIST   : {meta['artist']}\n"
        f"  ALBUM    : {meta['album']}\n"
        f"  YEAR     : {meta['year']}\n"
        f"  GENRE    : {meta['genre']}\n"
        f"  DURATION : {meta['duration']}\n"
        f"  SOURCE   : {song_path.name}\n"
        f"  LANGUAGE : {result.get('language', 'auto-detected')}\n"
        f"  EXTRACTED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"{sep}\n\n"
        f"── LYRICS ──────────────────────────────────────────\n\n"
        f"{clean_lyrics}\n\n"
        f"── TIMESTAMPED ─────────────────────────────────────\n\n"
        f"{timestamped_lyrics}\n"
    )

    out_path.write_text(content, encoding="utf-8")
    return out_path


# ── CSV ───────────────────────────────────────────────────────────────────────

CSV_COLUMNS = [
    "filename", "title", "artist", "album", "year", "genre",
    "duration", "detected_language", "word_count",
    "lyrics_file", "status", "error", "processed_at", "processing_time_sec"
]


def init_csv():
    """Create the CSV with headers if it doesn't exist yet."""
    if not METADATA_CSV.exists():
        with open(METADATA_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()


def append_csv_row(row: dict):
    """Append a single result row to the metadata CSV."""
    with open(METADATA_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Transcribe songs to lyrics using Whisper."
    )
    parser.add_argument(
        "--model", default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size (default: base). Larger = more accurate but slower."
    )
    parser.add_argument(
        "--language", default=None,
        help="Force a language code e.g. 'en', 'es', 'fr'. "
             "Omit to let Whisper auto-detect."
    )
    return parser.parse_args()


def main():
    args = parse_args()

    log.info("Project root : %s", PROJECT_ROOT)
    log.info("Input folder : %s", INPUT_DIR)
    log.info("Output folder: %s", OUTPUT_DIR)
    log.info("Whisper model: %s", args.model)

    # ── Validate input ────────────────────────────────────────────────────────
    if not INPUT_DIR.exists():
        sys.exit(
            f"\n❌  Input folder not found: {INPUT_DIR}\n"
            "    Create 'songdataraw/' in your project root and add audio files."
        )

    audio_files = sorted(
        f for f in INPUT_DIR.rglob("*")
        if f.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not audio_files:
        log.warning("No supported audio files found in %s", INPUT_DIR)
        log.warning("Supported: %s", ", ".join(sorted(SUPPORTED_EXTENSIONS)))
        return

    # ── Prepare output directories ────────────────────────────────────────────
    LYRICS_DIR.mkdir(parents=True, exist_ok=True)
    init_csv()

    # ── Load Whisper model ────────────────────────────────────────────────────
    log.info("Loading Whisper '%s' model (first run downloads it automatically) …",
             args.model)
    model = whisper.load_model(args.model)
    log.info("Model loaded. Processing %d file(s) …\n", len(audio_files))

    # ── Process each file ─────────────────────────────────────────────────────
    success_count = 0
    fail_count    = 0

    for song_path in tqdm(audio_files, desc="Transcribing", unit="song"):
        tqdm.write(f"\n▶  {song_path.name}")
        t_start = time.time()
        row = {
            "filename":     song_path.name,
            "processed_at": datetime.now().isoformat(),
        }

        try:
            meta   = get_audio_metadata(song_path)
            result = transcribe(song_path, model, args.language)

            lyrics_file = save_lyrics_file(song_path, meta, result)
            elapsed     = round(time.time() - t_start, 2)
            word_count  = len(result.get("text", "").split())

            tqdm.write(
                f"   ✔  Saved → {lyrics_file.name}  "
                f"({word_count} words, lang={result.get('language','?')}, {elapsed}s)"
            )

            row.update({
                **meta,
                "detected_language":   result.get("language", ""),
                "word_count":          word_count,
                "lyrics_file":         str(lyrics_file.relative_to(PROJECT_ROOT)),
                "status":              "success",
                "error":               "",
                "processing_time_sec": elapsed,
            })
            success_count += 1

        except Exception as exc:
            elapsed = round(time.time() - t_start, 2)
            tqdm.write(f"   ✘  Error: {exc}")
            row.update({
                "status":              "error",
                "error":               str(exc),
                "processing_time_sec": elapsed,
            })
            fail_count += 1

        append_csv_row(row)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'─' * 55}")
    print(f"  ✔  {success_count} song(s) transcribed successfully")
    if fail_count:
        print(f"  ✘  {fail_count} failed  (see metadata.csv for details)")
    print(f"  Lyrics folder : {LYRICS_DIR}")
    print(f"  Metadata CSV  : {METADATA_CSV}")
    print(f"{'─' * 55}\n")


if __name__ == "__main__":
    main()