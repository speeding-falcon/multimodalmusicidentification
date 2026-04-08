import re
import sys
import json
import pickle
import logging
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime

missing = []
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    missing.append("sentence-transformers")
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    import scipy.sparse as sp
except ImportError:
    missing.append("scikit-learn")

if missing:
    sys.exit(
        f"\n  Missing: {', '.join(missing)}\n"
        f"    pip install {' '.join(missing)}\n"
    )

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
LYRICS_DIR   = PROJECT_ROOT / "songlyrics" / "n3lyrics"
MODEL_DIR    = PROJECT_ROOT / "songlyrics" / "model"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Text extraction from .txt files
# ─────────────────────────────────────────────────────────────────────────────

def extract_clean_lyrics(txt_path: Path) -> tuple[str, dict]:

    raw = txt_path.read_text(encoding="utf-8", errors="ignore")

    # Pull metadata from header block
    meta = {"title": txt_path.stem, "artist": "Unknown", "album": "Unknown"}
    for line in raw.splitlines():
        for key in ("TITLE", "ARTIST", "ALBUM", "YEAR", "GENRE"):
            if line.strip().startswith(key):
                val = line.split(":", 1)[-1].strip()
                meta[key.lower()] = val


    lyrics_section = ""
    in_lyrics = False
    for line in raw.splitlines():
        if "── LYRICS" in line:
            in_lyrics = True
            continue
        if "── TIMESTAMPED" in line:
            break
        if in_lyrics:
            lyrics_section += line + "\n"

    # Fallback: if no section markers, use everything after the === header
    if not lyrics_section.strip():
        parts = raw.split("=" * 10)
        lyrics_section = parts[-1] if len(parts) > 1 else raw

    # Clean up
    clean = re.sub(r"\[.*?\]", "", lyrics_section)   # remove [MM:SS] stamps
    clean = re.sub(r"─+.*\n", "", clean)              # remove separator lines
    clean = re.sub(r"\s{3,}", "\n", clean)            # collapse whitespace
    clean = clean.strip()

    return clean, meta


def chunk_lyrics(text: str, chunk_size: int = 100) -> list[str]:

    words  = text.split()
    step   = chunk_size // 2      # 50% overlap
    chunks = []
    for i in range(0, max(1, len(words) - chunk_size + 1), step):
        chunks.append(" ".join(words[i: i + chunk_size]))
    if not chunks and words:
        chunks = [" ".join(words)]
    return chunks




def train(model_name: str):
    log.info("Project root : %s", PROJECT_ROOT)
    log.info("Lyrics dir   : %s", LYRICS_DIR)
    log.info("Model dir    : %s", MODEL_DIR)

    if not LYRICS_DIR.exists():
        sys.exit(
            f"\n  Lyrics folder not found: {LYRICS_DIR}\n"

        )

    txt_files = sorted(LYRICS_DIR.glob("*.txt"))
    if not txt_files:
        sys.exit(f"\n  No .txt files found in {LYRICS_DIR}")

    log.info("Found %d lyrics files. Extracting text", len(txt_files))

    # ── Build corpus ──────────────────────────────────────────────────────────
    # song_index: list of dicts, one per chunk
    # corpus:     list of text strings aligned with song_index
    song_index = []
    corpus     = []

    for txt_path in txt_files:
        lyrics, meta = extract_clean_lyrics(txt_path)
        if not lyrics.strip():
            log.warning("  Skipping empty lyrics: %s", txt_path.name)
            continue

        # Also store full lyrics as one entry (for whole-song embedding)
        chunks = chunk_lyrics(lyrics)

        for chunk in chunks:
            song_index.append({
                "file":    txt_path.name,
                "title":   meta.get("title",  txt_path.stem),
                "artist":  meta.get("artist", "Unknown"),
                "album":   meta.get("album",  "Unknown"),
                "snippet": lyrics[:200],   # preview only, not full lyrics
            })
            corpus.append(chunk)

        log.info("  %-40s  %d chunks", txt_path.name, len(chunks))

    log.info("\nTotal chunks in corpus: %d", len(corpus))

    # ── TF-IDF ────────────────────────────────────────────────────────────────
    log.info("\nFitting TF-IDF")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 3),
        sublinear_tf=True,
        min_df=1,
        max_df=0.95,
        analyzer="word",
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    log.info("  TF-IDF shape: %s", tfidf_matrix.shape)

    # ── Sentence embeddings ───────────────────────────────────────────────────
    log.info("\nLoading sentence-transformer '%s' …", model_name)
    st_model = SentenceTransformer(model_name)
    log.info("Encoding %d chunks", len(corpus))
    embeddings = st_model.encode(
        corpus,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,   # cosine via dot product
    )
    log.info("  Embeddings shape: %s", str(embeddings.shape))

    # ── Save ──────────────────────────────────────────────────────────────────
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    np.save(MODEL_DIR / "embeddings.npy", embeddings)
    sp.save_npz(str(MODEL_DIR / "tfidf_matrix.npz"), tfidf_matrix)

    with open(MODEL_DIR / "tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    with open(MODEL_DIR / "song_index.json", "w", encoding="utf-8") as f:
        json.dump(song_index, f, indent=2, ensure_ascii=False)

    config = {
        "trained_at":       datetime.now().isoformat(),
        "model_name":       model_name,
        "num_songs":        len(txt_files),
        "num_chunks":       len(corpus),
        "embedding_dim":    int(embeddings.shape[1]),
        "tfidf_vocab_size": len(vectorizer.vocabulary_),
    }
    with open(MODEL_DIR / "model_config.json", "w") as f:
        json.dump(config, f, indent=2)

    log.info("\n  Model saved to: %s", MODEL_DIR)
    log.info("   Songs indexed : %d", len(txt_files))
    log.info("   Chunks total  : %d", len(corpus))
    log.info("   Embedding dim : %d", embeddings.shape[1])
    log.info("   TF-IDF vocab  : %d", len(vectorizer.vocabulary_))
    print(f"\n  Training complete")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train lyrics matching model.")
    parser.add_argument(
        "--model-name", default="all-MiniLM-L6-v2",
        help="Sentence-transformer model (default: all-MiniLM-L6-v2, fast & good).\n"
             "Alternatives: all-mpnet-base-v2 (slower, better quality)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args.model_name)
