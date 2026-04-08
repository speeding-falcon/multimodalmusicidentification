"""
evaluate_models.py — AudioFi M4 Evaluation Harness
==================================================
Updated matching logic:
- Ground Truth: Filename BEFORE the first '_' (from testingclipsvoiced)
- Prediction: Filename BEFORE the '.mp3' (from songdatamedium)
"""

import sys, json, pickle, argparse, tempfile, time
from pathlib import Path
from collections import defaultdict
import numpy as np

# Dependencies check
_MISSING = []
for _pkg, _imp in [
    ("librosa", "librosa"),
    ("scipy", "scipy"),
    ("soundfile", "soundfile"),
    ("openai-whisper", "whisper"),
    ("sentence-transformers", "sentence_transformers"),
    ("scikit-learn", "sklearn"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
]:
    try:
        __import__(_imp)
    except ImportError:
        _MISSING.append(_pkg)

if _MISSING:
    sys.exit(f"\n❌ Missing packages. Run: pip install {' '.join(_MISSING)}\n")

import librosa, soundfile as sf, whisper
import scipy.sparse as sp_mod
from scipy.ndimage import maximum_filter, generate_binary_structure, iterate_structure
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# --- Constants from Design Approach ---
SR = 22050
N_FFT = 4096
HOP_LENGTH = 512
PEAK_NEIGHBOURHOOD = 20
MIN_AMP_DB = -40
DT_MIN, DT_MAX = 2, 200
FAN_OUT = 15
RECORD_SECONDS = 15  # As per your design text

PROJECT_ROOT = Path(__file__).resolve().parent
DB_DIR = PROJECT_ROOT / "peak_db"
MODEL_DIR = PROJECT_ROOT / "songlyrics" / "model"


# --- Fingerprinting Logic ---
def _spectrogram(y):
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH, window='hamming'))
    return librosa.amplitude_to_db(S, ref=np.max)


def _peaks(S_db):
    struct = generate_binary_structure(2, 1)
    struct = iterate_structure(struct, PEAK_NEIGHBOURHOOD)
    local_max = maximum_filter(S_db, footprint=struct) == S_db
    mask = local_max & (S_db > MIN_AMP_DB)
    fi, ti = np.where(mask)
    return sorted(zip(ti.tolist(), fi.tolist()))


def _hashes(peaks):
    out, n = [], len(peaks)
    for i, (t1, f1) in enumerate(peaks):
        found = 0
        for j in range(i + 1, n):
            t2, f2 = peaks[j];
            dt = t2 - t1
            if dt < DT_MIN: continue
            if dt > DT_MAX: break
            out.append(((int(f1) << 24) | (int(f2) << 10) | int(min(dt, 1023)), t1))
            found += 1
            if found >= FAN_OUT: break
    return out


def fingerprint(y): return _hashes(_peaks(_spectrogram(y)))


# --- Model Wrappers ---
class FingerprintModel:
    def __init__(self):
        self.hash_table = None
        self.song_index = None

    def load(self):
        with open(DB_DIR / "hashtable.pkl", "rb") as f:
            self.hash_table = pickle.load(f)
        with open(DB_DIR / "song_index.json", encoding="utf-8") as f:
            raw = json.load(f)
            self.song_index = {int(k): v for k, v in raw.items()}

    def predict(self, audio_path: Path):
        y, _ = librosa.load(str(audio_path), sr=SR, mono=True, duration=RECORD_SECONDS)
        qh = fingerprint(y)
        if not qh: return None
        matches = defaultdict(lambda: defaultdict(int))
        for h, tq in qh:
            if h in self.hash_table:
                for sid, tdb in self.hash_table[h]:
                    matches[sid][tdb - tq] += 1
        if not matches: return None
        best_sid = max(matches, key=lambda s: max(matches[s].values()))
        return Path(self.song_index[best_sid]["filename"]).stem.lower()


class LyricsModel:
    def __init__(self):
        self.embeddings = self.tfidf_mat = self.vectorizer = self.song_index = None
        self.st_model = self.whisper = None

    def load(self):
        self.embeddings = np.load(MODEL_DIR / "embeddings.npy")
        self.tfidf_mat = sp_mod.load_npz(str(MODEL_DIR / "tfidf_matrix.npz"))
        with open(MODEL_DIR / "tfidf_vectorizer.pkl", "rb") as f:
            self.vectorizer = pickle.load(f)
        with open(MODEL_DIR / "song_index.json", encoding="utf-8") as f:
            self.song_index = json.load(f)
        self.st_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.whisper = whisper.load_model("base")

    def predict(self, audio_path: Path):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            y, _ = librosa.load(str(audio_path), sr=SR, mono=True, duration=RECORD_SECONDS)
            sf.write(tmp.name, y, SR)
            res = self.whisper.transcribe(tmp.name)
        text = res.get("text", "").strip()
        if not text: return None

        # Semantic + TF-IDF Fusion
        q_emb = self.st_model.encode([text], normalize_embeddings=True)[0]
        sem = self.embeddings @ q_emb
        q_tf = self.vectorizer.transform([text])
        lex = np.asarray((self.tfidf_mat * q_tf.T).todense()).flatten()

        # Normalize and Fuse (Alpha = 0.5)
        def norm(a): return (a - a.min()) / (a.max() - a.min() + 1e-9)

        score = 0.5 * norm(sem) + 0.5 * norm(lex)

        best_idx = np.argmax(score)
        # Return filename stem for matching
        return Path(self.song_index[best_idx]["file"]).stem.lower()


# --- Evaluation Helpers ---
def get_ground_truth(clip_path: Path) -> str:
    """Extracts prefix before first underscore: 'songname_voice_01.mp3' -> 'songname'"""
    return clip_path.stem.split("_")[0].lower()


def save_cm(cm, labels, title, filename):
    plt.style.use('dark_background')
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='mako', xticklabels=labels, yticklabels=labels)
    plt.title(title, color='#00d4aa')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


# --- Main Logic ---
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", default="./testingclipsvoiced")
    args = parser.parse_args()

    clips_path = Path(args.clips)
    clips = sorted([p for p in clips_path.glob("*") if p.suffix.lower() in [".mp3", ".wav"]])

    fp_net = FingerprintModel()
    lp_net = LyricsModel()

    print("Loading Models...")
    fp_net.load()
    lp_net.load()

    y_true, y_fp, y_lp = [], [], []

    print(f"\nEvaluating {len(clips)} clips...")
    for p in clips:
        gt = get_ground_truth(p)
        y_true.append(gt)

        # Fingerprint Prediction
        pred_fp = fp_net.predict(p)
        # Check if GT is in the predicted filename (robust matching)
        y_fp.append(pred_fp if pred_fp and gt in pred_fp else "mismatch")

        # NLP Prediction
        pred_lp = lp_net.predict(p)
        y_lp.append(pred_lp if pred_lp and gt in pred_lp else "mismatch")

        print(f"File: {p.name[:20]}... | GT: {gt:<10} | FP: {y_fp[-1]:<15} | NLP: {y_lp[-1]:<15}")

    # Metrics
    labels = sorted(list(set(y_true)))

    for name, y_pred in [("Fingerprint", y_fp), ("Lyrics NLP", y_lp)]:
        # Filter predictions to only those in labels for CM accuracy
        y_pred_cleaned = [p if p in labels else "mismatch" for p in y_pred]
        all_labels = labels + ["mismatch"]

        acc = accuracy_score(y_true, [p if p in labels else "mismatch" for p in y_pred])
        print(f"\n--- {name} Results ---")
        print(f"Accuracy: {acc * 100:.2f}%")

        cm = confusion_matrix(y_true, [p if p in labels else "none" for p in y_pred], labels=labels)
        save_cm(cm, labels, f"{name} Confusion Matrix", f"{name.lower().replace(' ', '_')}_cm.png")


if __name__ == "__main__":
    main()