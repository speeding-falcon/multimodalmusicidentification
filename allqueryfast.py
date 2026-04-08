import sys
import json
import pickle
import threading
import tempfile
import time
import numpy as np
from pathlib import Path
from collections import defaultdict

missing_packages = []
for package, import_name in [
    ("librosa",               "librosa"),
    ("scipy",                 "scipy"),
    ("sounddevice",           "sounddevice"),
    ("soundfile",             "soundfile"),
    ("openai-whisper",        "whisper"),
    ("sentence-transformers", "sentence_transformers"),
    ("scikit-learn",          "sklearn"),
    ("noisereduce",           "noisereduce"),
]:
    try:
        __import__(import_name)
    except ImportError:
        missing_packages.append(package)

if missing_packages:
    sys.exit(f"please install these first: pip install {' '.join(missing_packages)}")

import librosa
import noisereduce as nr
import sounddevice as sd
import soundfile as sf
import scipy.sparse as sp
import whisper
import tkinter as tk
from tkinter import filedialog, messagebox
from scipy.ndimage import maximum_filter, generate_binary_structure, iterate_structure
from sentence_transformers import SentenceTransformer

BASE_DIR    = Path(__file__).resolve().parent
DB_DIR      = BASE_DIR / "peak_db"
HASH_FILE   = DB_DIR / "hashtable.pkl"
INDEX_FILE  = DB_DIR / "song_index.json"
STATS_FILE  = DB_DIR / "db_stats.json"
MODEL_DIR   = BASE_DIR / "songlyrics" / "model"

RECORD_SECONDS  = 15
SAMPLE_RATE     = 22050
FFT_SIZE        = 4096
HOP             = 512
NEIGHBORHOOD    = 20
MIN_DB          = -40
TIME_MIN        = 2
TIME_MAX        = 200
FAN_OUT         = 15

# Combined-score thresholds
FP_AMBIGUOUS_VOTES = 5   # gap between #1 and #2 below this -> fp is ambiguous
LYR_MIN_WORDS      = 2   # whisper word count below this -> lyrics is unreliable

SUPPORTED_FORMATS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}

BG      = "#0e0e12"
PANEL   = "#13131a"
CARD    = "#1a1a24"
BORDER  = "#2a2a3a"
DIVIDER = "#222230"
ACCENT  = "#00d4aa"
ACCENT2 = "#7c5cfc"
RED     = "#ff4560"
AMBER   = "#ffa726"
GREEN   = "#69f0ae"
TEXT    = "#e8e8f0"
MUTED   = "#55556a"
WHITE   = "#ffffff"

F_TITLE  = ("Consolas", 11, "bold")
F_BODY   = ("Consolas", 10)
F_SMALL  = ("Consolas", 8)
F_BIG    = ("Consolas", 28, "bold")
F_HEADER = ("Consolas", 9, "bold")


# ── audio helpers ──────────────────────────────────────────────────────────────

def get_spectrogram(audio):
    stft = np.abs(librosa.stft(audio, n_fft=FFT_SIZE, hop_length=HOP))
    return librosa.amplitude_to_db(stft, ref=np.max)


def find_peaks(spec_db):
    structure = generate_binary_structure(2, 1)
    structure = iterate_structure(structure, NEIGHBORHOOD)
    is_local_max = (maximum_filter(spec_db, footprint=structure) == spec_db)
    is_loud_enough = spec_db > MIN_DB
    is_background = (spec_db == spec_db.min())
    peak_mask = is_local_max & is_loud_enough & ~is_background
    freq_bins, time_frames = np.where(peak_mask)
    return sorted(zip(time_frames.tolist(), freq_bins.tolist()))


def make_hashes(peaks):
    hash_list = []
    total = len(peaks)
    for i, (t1, f1) in enumerate(peaks):
        found = 0
        for j in range(i + 1, total):
            t2, f2 = peaks[j]
            dt = t2 - t1
            if dt < TIME_MIN:
                continue
            if dt > TIME_MAX:
                break
            h = (int(f1) << 24) | (int(f2) << 10) | int(min(dt, 1023))
            hash_list.append((h, t1))
            found += 1
            if found >= FAN_OUT:
                break
    return hash_list


def fingerprint_audio(audio):
    spec = get_spectrogram(audio)
    peaks = find_peaks(spec)
    return make_hashes(peaks)


# ── matchers ──────────────────────────────────────────────────────────────────

class FingerprintMatcher:
    def __init__(self):
        self.hash_table = None
        self.song_index = None
        self.loaded = False
        self.error = None

    def load(self):
        try:
            if not HASH_FILE.exists():
                self.error = "hashtable.pkl not found.\nRun build_fingerprint_db.py first."
                return
            if not INDEX_FILE.exists():
                self.error = "song_index.json not found.\nRun build_fingerprint_db.py first."
                return
            with open(HASH_FILE, "rb") as f:
                self.hash_table = pickle.load(f)
            with open(INDEX_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
                self.song_index = {int(k): v for k, v in raw.items()}
            self.loaded = True
        except Exception as e:
            self.error = str(e)

    def match(self, audio, top_k=5):
        if not self.loaded:
            return [], {}
        t0 = time.time()
        query_hashes = fingerprint_audio(audio)
        n_query = len(query_hashes)
        if n_query == 0:
            return [], {"error": "no peaks found"}

        matches = defaultdict(lambda: defaultdict(int))
        hits_total = 0
        for h, t_query in query_hashes:
            if h in self.hash_table:
                for (song_id, t_db) in self.hash_table[h]:
                    matches[song_id][t_db - t_query] += 1
                    hits_total += 1

        if not matches:
            return [], {"query_hashes": n_query, "hits": 0}

        results = []
        for song_id, offset_votes in matches.items():
            best_offset = max(offset_votes, key=offset_votes.get)
            best_votes = offset_votes[best_offset]
            conf = min(best_votes / max(n_query, 1) * 100, 100.0)
            info = self.song_index.get(song_id, {})
            results.append({
                "song_id":       song_id,
                "name":          info.get("name", f"Song {song_id}"),
                "filename":      info.get("filename", ""),
                "votes":         best_votes,
                "offset_sec":    round(best_offset * HOP / SAMPLE_RATE, 1),
                "confidence":    round(conf, 1),
                "total_offsets": len(offset_votes),
            })

        results.sort(key=lambda x: x["votes"], reverse=True)
        debug = {
            "query_hashes": n_query,
            "songs_hit":    len(matches),
            "total_hits":   hits_total,
            "elapsed_ms":   round((time.time() - t0) * 1000),
        }
        return results[:top_k], debug


class LyricsMatcher:
    def __init__(self):
        self.loaded = False
        self.embeddings = None
        self.tfidf_mat = None
        self.vectorizer = None
        self.song_index = None
        self.st_model = None
        self.whisper_model = whisper.load_model("base")   # whisper base lives here
        self.config = {}

    def load(self):
        required = [
            MODEL_DIR / "embeddings.npy",
            MODEL_DIR / "tfidf_matrix.npz",
            MODEL_DIR / "tfidf_vectorizer.pkl",
            MODEL_DIR / "song_index.json",
        ]
        for p in required:
            if not p.exists():
                return f"Model file not found: {p.name}\nRun train_lyrics_model.py first."

        self.embeddings = np.load(MODEL_DIR / "embeddings.npy")
        self.tfidf_mat = sp.load_npz(str(MODEL_DIR / "tfidf_matrix.npz"))
        with open(MODEL_DIR / "tfidf_vectorizer.pkl", "rb") as f:
            self.vectorizer = pickle.load(f)
        with open(MODEL_DIR / "song_index.json", encoding="utf-8") as f:
            self.song_index = json.load(f)
        try:
            with open(MODEL_DIR / "model_config.json") as f:
                self.config = json.load(f)
        except Exception:
            pass

        model_name = self.config.get("model_name", "all-MiniLM-L6-v2")
        self.st_model = SentenceTransformer(model_name)
        self.whisper_model = whisper.load_model("medium")
        self.loaded = True
        return None

    def transcribe(self, audio_buf, source_file=None):
        """
        Transcribe audio using Whisper medium, optimised for noisy/distorted audio.

        Pipeline:
          1. Load audio as float32 mono at SAMPLE_RATE.
          2. Two-pass noise reduction via noisereduce.
          3. Peak-normalise to [-1, 1].
          4. Whisper medium with beam search, temperature fallback,
             and no previous-text conditioning to avoid hallucination loops.
        """
        # 1. get raw audio
        if source_file:
            audio, _ = librosa.load(str(source_file), sr=SAMPLE_RATE, mono=True)
        else:
            audio = audio_buf.copy()

        # 2. noise reduction (two-pass)
        # stationary pass: removes constant background hiss / hum
        audio = nr.reduce_noise(
            y=audio, sr=SAMPLE_RATE,
            stationary=True,
            prop_decrease=0.75,
        )
        # non-stationary pass: attenuates music bleed and room artefacts
        audio = nr.reduce_noise(
            y=audio, sr=SAMPLE_RATE,
            stationary=False,
            prop_decrease=0.5,
        )

        # 3. peak-normalise
        peak = np.max(np.abs(audio))
        if peak > 1e-6:
            audio = audio / peak

        # 4. write temp WAV and transcribe
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        sf.write(tmp_path, audio, SAMPLE_RATE)
        try:
            result = self.whisper_model.transcribe(
                tmp_path,
                beam_size=3,
                best_of=3,
                temperature=(0.0, 0.5 ,1.0),
                condition_on_previous_text=False,
                no_speech_threshold=0.2,
            )
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        return result.get("text", "").strip()

    def match(self, query_text, top_k=5):
        if not self.loaded:
            return []

        q_emb = self.st_model.encode(
            [query_text], normalize_embeddings=True, convert_to_numpy=True
        )[0]
        sem_scores = self.embeddings @ q_emb

        q_tfidf = self.vectorizer.transform([query_text])
        lex_scores = np.asarray((self.tfidf_mat * q_tfidf.T).todense()).flatten()

        def norm(arr):
            mn, mx = arr.min(), arr.max()
            return (arr - mn) / (mx - mn + 1e-9)

        hybrid = 0.6 * norm(sem_scores) + 0.4 * norm(lex_scores)

        song_scores = {}
        song_meta = {}
        for idx, score in enumerate(hybrid):
            entry = self.song_index[idx]
            fname = entry["file"]
            if fname not in song_scores or score > song_scores[fname]:
                song_scores[fname] = float(score)
                song_meta[fname] = entry

        ranked = sorted(song_scores.items(), key=lambda x: x[1], reverse=True)
        results = []
        for fname, score in ranked[:top_k]:
            meta = song_meta[fname]
            results.append({
                "file":       fname,
                "title":      meta.get("title", fname),
                "artist":     meta.get("artist", "Unknown"),
                "album":      meta.get("album", "Unknown"),
                "score":      score,
                "confidence": f"{score * 100:.1f}%",
                "snippet":    meta.get("snippet", ""),
            })
        return results


# ── combined-score logic ───────────────────────────────────────────────────────

def compute_combined(fp_results, lyr_results, lyr_text):
    """
    Arbitrate between both models and return a summary dict:
        winner        - display name of best guess
        artist        - artist string (lyrics side) or ""
        combined_pct  - 0-100 float overall confidence
        fp_score      - 0-100 normalised fingerprint contribution
        lyr_score     - 0-100 normalised lyrics contribution
        source        - "fingerprint" | "lyrics" | "both" | "none"
        reason        - human-readable explanation of priority logic
        fp_ambiguous  - bool
        lyr_weak      - bool
    """
    word_count   = len(lyr_text.split()) if lyr_text else 0
    lyr_weak     = word_count < LYR_MIN_WORDS

    fp_top_votes = fp_results[0]["votes"] if fp_results else 0
    fp_2nd_votes = fp_results[1]["votes"] if len(fp_results) > 1 else 0
    fp_gap       = fp_top_votes - fp_2nd_votes
    fp_ambiguous = fp_gap < FP_AMBIGUOUS_VOTES and bool(fp_results)

    # normalise to 0-100
    if fp_results:
        fp_score = min(fp_top_votes / max(fp_top_votes, 1) * 100, 100.0)
        if fp_ambiguous:
            fp_score *= 0.60      # penalise ambiguous fingerprint
    else:
        fp_score = 0.0

    if lyr_results and not lyr_weak:
        lyr_score = lyr_results[0]["score"] * 100
    else:
        lyr_score = 0.0

    # ── priority arbitration ──────────────────────────────────────────────
    if not fp_results and not lyr_results:
        return {
            "winner": "No match found", "artist": "",
            "combined_pct": 0, "fp_score": 0, "lyr_score": 0,
            "source": "none",
            "reason": "Neither model returned a result.",
            "fp_ambiguous": False, "lyr_weak": lyr_weak,
        }

    # Case 1 - lyrics unreliable (too few words): hard-fallback to fingerprint
    if lyr_weak:
        winner = fp_results[0]["name"] if fp_results else "No match"
        return {
            "winner": winner, "artist": "",
            "combined_pct": round(fp_score, 1),
            "fp_score": round(fp_score, 1), "lyr_score": 0.0,
            "source": "fingerprint",
            "reason": (f"Whisper detected only {word_count} word(s) — too few for "
                       f"reliable lyrics matching. Fingerprint result used exclusively."),
            "fp_ambiguous": fp_ambiguous, "lyr_weak": True,
        }

    # Case 2 - fingerprint ambiguous (small vote gap): defer to lyrics
    if fp_ambiguous and lyr_results:
        winner   = lyr_results[0]["title"]
        artist   = lyr_results[0]["artist"]
        combined = max(lyr_score, fp_score * 0.5)
        return {
            "winner": winner, "artist": artist,
            "combined_pct": round(min(combined, 100.0), 1),
            "fp_score": round(fp_score, 1), "lyr_score": round(lyr_score, 1),
            "source": "lyrics",
            "reason": (f"Fingerprint top-2 gap was only {fp_gap} vote(s) "
                       f"(threshold: {FP_AMBIGUOUS_VOTES}) — too close to call. "
                       f"Deferring to lyrics model."),
            "fp_ambiguous": True, "lyr_weak": False,
        }

    # Case 3 - both reliable: weighted blend (FP 60% / Lyrics 40%)
    combined = 0.60 * fp_score + 0.40 * lyr_score
    fp_name  = fp_results[0]["name"]   if fp_results  else None
    lyr_name = lyr_results[0]["title"] if lyr_results else None

    if fp_results and lyr_results:
        if fp_score >= lyr_score:
            winner, artist, source = fp_name, lyr_results[0].get("artist", ""), "both"
            reason = "Both models agree — fingerprint weighted 60%, lyrics 40%."
        else:
            winner, artist, source = lyr_name, lyr_results[0]["artist"], "both"
            reason = "Both models ran; lyrics confidence edged out fingerprint in the blend."
    elif fp_results:
        winner, artist, source = fp_name, "", "fingerprint"
        reason = "Lyrics model unavailable — fingerprint only."
    else:
        winner, artist, source = lyr_name, lyr_results[0]["artist"], "lyrics"
        reason = "Fingerprint db unavailable — lyrics only."

    return {
        "winner": winner, "artist": artist,
        "combined_pct": round(min(combined, 100.0), 1),
        "fp_score": round(fp_score, 1), "lyr_score": round(lyr_score, 1),
        "source": source, "reason": reason,
        "fp_ambiguous": fp_ambiguous, "lyr_weak": False,
    }


# ── main app ───────────────────────────────────────────────────────────────────

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Song Identifier")
        self.configure(bg=BG)
        self.geometry("1100x900")
        self.minsize(900, 700)
        self.resizable(True, True)

        self.fp_matcher   = FingerprintMatcher()
        self.lyr_matcher  = LyricsMatcher()
        self.audio_buf    = None
        self._source_file = None
        self._recording   = False
        self._countdown   = 0

        self._fp_ready  = False
        self._lyr_ready = False

        # combined-result state (reset on each new query)
        self._fp_results  = None
        self._fp_debug    = None
        self._lyr_results = None
        self._lyr_text    = None
        self._fp_done     = False
        self._lyr_done    = False

        self._build_ui()
        threading.Thread(target=self._load_all, daemon=True).start()

    # ── UI construction ────────────────────────────────────────────────────

    def _build_ui(self):
        top = tk.Frame(self, bg=BG)
        top.pack(fill="x", padx=24, pady=(18, 0))

        tk.Label(top, text="SONG", font=("Consolas", 20, "bold"),
                 fg=ACCENT, bg=BG).pack(side="left")
        tk.Label(top, text="ID", font=("Consolas", 20, "bold"),
                 fg=ACCENT2, bg=BG).pack(side="left", padx=(4, 0))
        tk.Label(top, text="  dual-mode audio identifier",
                 font=F_SMALL, fg=MUTED, bg=BG).pack(side="left", pady=(6, 0))

        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=24, pady=(10, 0))

        self.status_var = tk.StringVar(value="loading models and database...")
        self.status_lbl = tk.Label(self, textvariable=self.status_var,
                                   font=F_SMALL, fg=MUTED, bg=BG, anchor="w")
        self.status_lbl.pack(fill="x", padx=24, pady=(6, 0))

        ctrl = tk.Frame(self, bg=BG)
        ctrl.pack(fill="x", padx=24, pady=10)

        self.rec_btn = tk.Button(
            ctrl, text=f"⏺  Record  {RECORD_SECONDS}s",
            font=F_TITLE, fg=BG, bg=ACCENT,
            activebackground=RED, activeforeground=WHITE,
            relief="flat", cursor="hand2", padx=18, pady=10,
            command=self._on_record, state="disabled",
        )
        self.rec_btn.pack(side="left")

        self.file_btn = tk.Button(
            ctrl, text="📂  Load File",
            font=F_BODY, fg=TEXT, bg=CARD,
            activebackground=BORDER,
            relief="flat", cursor="hand2", padx=12, pady=10,
            command=self._on_load_file, state="disabled",
        )
        self.file_btn.pack(side="left", padx=(10, 0))

        self.countdown_lbl = tk.Label(ctrl, text="", font=F_BIG, fg=RED, bg=BG)
        self.countdown_lbl.pack(side="left", padx=(16, 0))

        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=24, pady=(4, 0))

        # ── two result panels (expand to fill available space) ─────────────
        panels = tk.Frame(self, bg=BG)
        panels.pack(fill="both", expand=True, padx=0, pady=0)
        panels.columnconfigure(0, weight=1)
        panels.columnconfigure(1, weight=1)
        panels.rowconfigure(0, weight=1)

        self.left_panel  = self._make_panel(panels, "FINGERPRINT MATCH", ACCENT,  0)
        self.right_panel = self._make_panel(panels, "LYRICS MATCH",      ACCENT2, 1)

        self.fp_scroll_inner  = self.left_panel
        self.lyr_scroll_inner = self.right_panel

        # ── combined result strip (fixed height at bottom) ─────────────────
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=24)

        combined_wrapper = tk.Frame(self, bg=PANEL,
                                    highlightbackground=DIVIDER,
                                    highlightthickness=1)
        combined_wrapper.pack(fill="x", padx=12, pady=(0, 10))

        chdr = tk.Frame(combined_wrapper, bg=PANEL)
        chdr.pack(fill="x", padx=14, pady=(10, 4))
        tk.Label(chdr, text="▌ ", font=F_HEADER, fg=WHITE, bg=PANEL).pack(side="left")
        tk.Label(chdr, text="COMBINED RESULT", font=F_HEADER, fg=WHITE, bg=PANEL).pack(side="left")

        tk.Frame(combined_wrapper, bg=DIVIDER, height=1).pack(fill="x", padx=14, pady=(0, 6))

        self._combined_body = tk.Frame(combined_wrapper, bg=PANEL)
        self._combined_body.pack(fill="x", padx=14, pady=(0, 10))

        tk.Label(self._combined_body, text="waiting for results...",
                 font=F_BODY, fg=MUTED, bg=PANEL, pady=6).pack(side="left")

    def _make_panel(self, parent, title, color, col):
        wrapper = tk.Frame(parent, bg=PANEL,
                           highlightbackground=DIVIDER, highlightthickness=1)
        wrapper.grid(row=0, column=col, sticky="nsew",
                     padx=(12 if col == 0 else 0, 0 if col == 0 else 12),
                     pady=10)

        hdr = tk.Frame(wrapper, bg=PANEL)
        hdr.pack(fill="x", padx=14, pady=(12, 4))
        tk.Label(hdr, text="▌ ", font=F_HEADER, fg=color, bg=PANEL).pack(side="left")
        tk.Label(hdr, text=title, font=F_HEADER, fg=color, bg=PANEL).pack(side="left")

        tk.Frame(wrapper, bg=DIVIDER, height=1).pack(fill="x", padx=14, pady=(0, 6))

        canvas = tk.Canvas(wrapper, bg=PANEL, bd=0, highlightthickness=0)
        sb = tk.Scrollbar(wrapper, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        inner = tk.Frame(canvas, bg=PANEL)
        win = canvas.create_window((0, 0), window=inner, anchor="nw")

        inner.bind("<Configure>",
                   lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>",
                    lambda e: canvas.itemconfig(win, width=e.width))
        canvas.bind_all("<MouseWheel>",
                        lambda e: canvas.yview_scroll(-1 * (e.delta // 120), "units"))

        tk.Label(inner, text="waiting for audio...",
                 font=F_BODY, fg=MUTED, bg=PANEL, pady=20).pack()

        return inner

    # ── model loading ──────────────────────────────────────────────────────

    def _load_all(self):
        self.fp_matcher.load()
        if self.fp_matcher.error:
            self.after(0, lambda: self._set_status(
                f"fingerprint db: {self.fp_matcher.error}", AMBER))
        else:
            self._fp_ready = True

        self.after(0, lambda: self._set_status(
            "loading whisper and lyrics model...", MUTED))

        err = self.lyr_matcher.load()
        if err:
            self.after(0, lambda: self._set_status(f"lyrics model: {err}", AMBER))
        else:
            self._lyr_ready = True

        if self._fp_ready or self._lyr_ready:
            fp_songs  = len(self.fp_matcher.song_index) if self._fp_ready else 0
            lyr_songs = (len(set(e["file"] for e in self.lyr_matcher.song_index))
                         if self._lyr_ready else 0)
            msg = (f"ready  ·  fingerprint: {fp_songs} songs"
                   f"  ·  lyrics: {lyr_songs} songs")
            self.after(0, lambda: (
                self._set_status(msg, GREEN),
                self.rec_btn.config(state="normal"),
                self.file_btn.config(state="normal"),
            ))
        else:
            self.after(0, lambda: self._set_status(
                "both models failed to load", RED))

    # ── input handlers ─────────────────────────────────────────────────────

    def _on_record(self):
        if self._recording:
            return
        self._recording = True
        self._source_file = None
        self.rec_btn.config(state="disabled", text="⏺  Recording...", bg=RED)
        self.file_btn.config(state="disabled")
        self._set_status(f"recording for {RECORD_SECONDS} seconds...", RED)
        self._clear_panels()
        self._countdown = RECORD_SECONDS
        self._tick()
        threading.Thread(target=self._do_record, daemon=True).start()

    def _tick(self):
        if self._countdown > 0:
            self.countdown_lbl.config(text=str(self._countdown))
            self._countdown -= 1
            self.after(1000, self._tick)
        else:
            self.countdown_lbl.config(text="")

    def _do_record(self):
        frames = sd.rec(int(RECORD_SECONDS * SAMPLE_RATE),
                        samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        sd.wait()
        self.audio_buf = frames.flatten()
        self.after(0, self._on_record_done)

    def _on_record_done(self):
        self._recording = False
        self.rec_btn.config(state="normal",
                            text=f"⏺  Record  {RECORD_SECONDS}s", bg=ACCENT)
        self.file_btn.config(state="normal")
        self._set_status("processing audio...", ACCENT)
        threading.Thread(target=self._run_both, daemon=True).start()

    def _on_load_file(self):
        path = filedialog.askopenfilename(
            title="select audio clip",
            filetypes=[("Audio", "*.mp3 *.wav *.flac *.ogg *.m4a *.aac"),
                       ("All", "*.*")]
        )
        if not path:
            return
        self._source_file = path
        self._set_status(f"loading {Path(path).name}...", ACCENT)
        self._clear_panels()
        threading.Thread(target=self._load_and_run, args=(path,), daemon=True).start()

    def _load_and_run(self, path):
        try:
            y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True,
                                duration=RECORD_SECONDS)
            self.audio_buf = y
            self._run_both()
        except Exception as e:
            self.after(0, lambda: (
                self._set_status(f"load error: {e}", RED),
                messagebox.showerror("Error", str(e)),
            ))

    # ── parallel processing ────────────────────────────────────────────────

    def _run_both(self):
        t1 = threading.Thread(target=self._run_fingerprint, daemon=True)
        t2 = threading.Thread(target=self._run_lyrics,      daemon=True)
        t1.start()
        t2.start()

    def _run_fingerprint(self):
        if not self._fp_ready:
            self._fp_results = []
            self._fp_debug   = {}
            self._fp_done    = True
            self.after(0, lambda: self._show_fp_error("fingerprint db not loaded"))
            self.after(0, self._try_show_combined)
            return
        try:
            results, debug   = self.fp_matcher.match(self.audio_buf, top_k=5)
            self._fp_results = results
            self._fp_debug   = debug
            self._fp_done    = True
            self.after(0, lambda: self._show_fp_results(results, debug))
        except Exception as e:
            self._fp_results = []
            self._fp_debug   = {}
            self._fp_done    = True
            self.after(0, lambda: self._show_fp_error(str(e)))
        self.after(0, self._try_show_combined)

    def _run_lyrics(self):
        if not self._lyr_ready:
            self._lyr_results = []
            self._lyr_text    = ""
            self._lyr_done    = True
            self.after(0, lambda: self._show_lyr_error("lyrics model not loaded"))
            self.after(0, self._try_show_combined)
            return
        try:
            # transcription is now fully handled inside LyricsMatcher
            text = self.lyr_matcher.transcribe(self.audio_buf, self._source_file)
            self._lyr_text = text

            if not text:
                self._lyr_results = []
                self._lyr_done    = True
                self.after(0, lambda: self._show_lyr_error("no speech detected"))
                self.after(0, self._try_show_combined)
                return

            matches           = self.lyr_matcher.match(text, top_k=5)
            self._lyr_results = matches
            self._lyr_done    = True
            self.after(0, lambda: self._show_lyr_results(matches, text))
        except Exception as e:
            self._lyr_results = []
            self._lyr_text    = ""
            self._lyr_done    = True
            self.after(0, lambda: self._show_lyr_error(str(e)))
        self.after(0, self._try_show_combined)

    # ── combined panel ─────────────────────────────────────────────────────

    def _try_show_combined(self):
        """Render combined panel only once both models have finished."""
        if not (self._fp_done and self._lyr_done):
            return
        c = compute_combined(
            self._fp_results  or [],
            self._lyr_results or [],
            self._lyr_text    or "",
        )
        self._render_combined(c)

    def _render_combined(self, c):
        for w in self._combined_body.winfo_children():
            w.destroy()

        source_color = {
            "fingerprint": ACCENT,
            "lyrics":      ACCENT2,
            "both":        GREEN,
            "none":        MUTED,
        }.get(c["source"], MUTED)

        badge_label = {
            "fingerprint": "FP",
            "lyrics":      "LYR",
            "both":        "FP+LYR",
            "none":        "—",
        }.get(c["source"], "?")

        # score bars (packed RIGHT first so they are never crowded out)
        right = tk.Frame(self._combined_body, bg=PANEL)
        right.pack(side="right", padx=(10, 0))

        def _score_row(label, value, color, height=6):
            row = tk.Frame(right, bg=PANEL)
            row.pack(fill="x", pady=1)
            tk.Label(row, text=f"{label:<8}", font=("Consolas", 7),
                     fg=MUTED, bg=PANEL, width=8, anchor="w").pack(side="left")
            bar_bg = tk.Frame(row, bg=BORDER, width=90, height=height)
            bar_bg.pack(side="left", padx=(4, 4))
            bar_bg.pack_propagate(False)
            fill_w = max(2, int(90 * min(value / 100.0, 1.0)))
            tk.Frame(bar_bg, bg=color, width=fill_w, height=height).place(x=0, y=0)
            tk.Label(row, text=f"{value:.0f}%", font=("Consolas", 7),
                     fg=color, bg=PANEL, width=5, anchor="e").pack(side="left")

        _score_row("FP",     c["fp_score"],  ACCENT)
        _score_row("Lyrics", c["lyr_score"], ACCENT2)

        tk.Frame(right, bg=DIVIDER, height=1).pack(fill="x", pady=(3, 2))

        combined_color = (GREEN if c["combined_pct"] >= 50 else
                          AMBER if c["combined_pct"] >= 20 else RED)
        comb_row = tk.Frame(right, bg=PANEL)
        comb_row.pack(fill="x", pady=1)
        tk.Label(comb_row, text="SCORE   ", font=("Consolas", 7, "bold"),
                 fg=WHITE, bg=PANEL, width=8, anchor="w").pack(side="left")
        bar_bg2 = tk.Frame(comb_row, bg=BORDER, width=90, height=9)
        bar_bg2.pack(side="left", padx=(4, 4))
        bar_bg2.pack_propagate(False)
        fill_w2 = max(2, int(90 * min(c["combined_pct"] / 100.0, 1.0)))
        tk.Frame(bar_bg2, bg=combined_color, width=fill_w2, height=9).place(x=0, y=0)
        tk.Label(comb_row, text=f"{c['combined_pct']:.0f}%",
                 font=("Consolas", 11, "bold"),
                 fg=combined_color, bg=PANEL).pack(side="left")

        # winner name + reason (left, expands to fill remaining space)
        left = tk.Frame(self._combined_body, bg=PANEL)
        left.pack(side="left", fill="x", expand=True)

        name_row = tk.Frame(left, bg=PANEL)
        name_row.pack(fill="x")
        tk.Label(name_row, text=f" {badge_label} ",
                 font=("Consolas", 8, "bold"),
                 fg=BG, bg=source_color, padx=4, pady=2).pack(side="left")
        tk.Label(name_row, text=f"  {c['winner']}",
                 font=("Consolas", 14, "bold"),
                 fg=source_color, bg=PANEL).pack(side="left")

        if c.get("artist"):
            tk.Label(left, text=f"by {c['artist']}",
                     font=F_SMALL, fg=MUTED, bg=PANEL, anchor="w").pack(fill="x")

        tk.Label(left, text=c["reason"],
                 font=("Consolas", 7), fg=MUTED, bg=PANEL,
                 anchor="w", wraplength=560, justify="left").pack(fill="x", pady=(3, 0))

        flags = []
        if c["fp_ambiguous"]:
            flags.append((f"⚠ FP gap < {FP_AMBIGUOUS_VOTES} votes", AMBER))
        if c["lyr_weak"]:
            flags.append((f"⚠ lyrics < {LYR_MIN_WORDS} words", AMBER))
        if flags:
            flag_row = tk.Frame(left, bg=PANEL)
            flag_row.pack(fill="x", pady=(3, 0))
            for txt, col in flags:
                tk.Label(flag_row, text=txt,
                         font=("Consolas", 7, "bold"),
                         fg=col, bg=PANEL, padx=4).pack(side="left")

    # ── panel helpers ──────────────────────────────────────────────────────

    def _clear_panels(self):
        self._fp_results  = None
        self._fp_debug    = None
        self._lyr_results = None
        self._lyr_text    = None
        self._fp_done     = False
        self._lyr_done    = False

        for panel in [self.fp_scroll_inner, self.lyr_scroll_inner]:
            for w in panel.winfo_children():
                w.destroy()
            tk.Label(panel, text="processing...",
                     font=F_BODY, fg=MUTED, bg=PANEL, pady=20).pack()

        for w in self._combined_body.winfo_children():
            w.destroy()
        tk.Label(self._combined_body, text="processing...",
                 font=F_BODY, fg=MUTED, bg=PANEL, pady=6).pack(side="left")

    def _show_fp_error(self, msg):
        for w in self.fp_scroll_inner.winfo_children():
            w.destroy()
        tk.Label(self.fp_scroll_inner, text=msg,
                 font=F_BODY, fg=AMBER, bg=PANEL, pady=20, wraplength=400).pack()

    def _show_lyr_error(self, msg):
        for w in self.lyr_scroll_inner.winfo_children():
            w.destroy()
        tk.Label(self.lyr_scroll_inner, text=msg,
                 font=F_BODY, fg=AMBER, bg=PANEL, pady=20, wraplength=400).pack()

    def _show_fp_results(self, results, debug):
        for w in self.fp_scroll_inner.winfo_children():
            w.destroy()

        if debug:
            info = (f"hashes: {debug.get('query_hashes','?')}  ·  "
                    f"hits: {debug.get('total_hits','?')}  ·  "
                    f"{debug.get('elapsed_ms','?')}ms")
            tk.Label(self.fp_scroll_inner, text=info,
                     font=("Consolas", 7), fg=MUTED, bg=PANEL, anchor="w"
                     ).pack(fill="x", padx=10, pady=(2, 4))

        if not results:
            tk.Label(self.fp_scroll_inner, text="no match found",
                     font=F_BODY, fg=AMBER, bg=PANEL, pady=14).pack()
            self._update_status_fp(False)
            return

        MEDALS    = ["🥇", "🥈", "🥉", "4.", "5."]
        max_votes = max(r["votes"] for r in results)

        for i, r in enumerate(results):
            is_top = (i == 0)
            card = tk.Frame(self.fp_scroll_inner, bg=CARD,
                            highlightbackground=ACCENT if is_top else BORDER,
                            highlightthickness=1)
            card.pack(fill="x", padx=8, pady=(0, 5))

            row = tk.Frame(card, bg=CARD)
            row.pack(fill="x", padx=10, pady=8)

            # ── FIX: pack votes block on the RIGHT *first* so expand=True
            #    on the info frame cannot crowd it off screen ──────────────
            conf_col = (GREEN if r["confidence"] > 20 else
                        AMBER if r["confidence"] > 8 else RED)

            right = tk.Frame(row, bg=CARD)
            right.pack(side="right", padx=(6, 0))

            tk.Label(right, text=str(r["votes"]),
                     font=("Consolas", 16, "bold"), fg=conf_col, bg=CARD).pack(anchor="e")
            tk.Label(right, text="votes",
                     font=("Consolas", 7), fg=MUTED, bg=CARD).pack(anchor="e")

            pct = r["votes"] / max(max_votes, 1)
            bar_bg = tk.Frame(right, bg=BORDER, width=80, height=4)
            bar_bg.pack(pady=(3, 0))
            bar_bg.pack_propagate(False)
            tk.Frame(bar_bg, bg=conf_col,
                     width=max(2, int(80 * pct)), height=4).place(x=0, y=0)

            # medal + info block (left side, expands into remaining space)
            tk.Label(row, text=MEDALS[i], font=("Consolas", 13, "bold"),
                     fg=ACCENT if is_top else MUTED, bg=CARD).pack(side="left")

            info = tk.Frame(row, bg=CARD)
            info.pack(side="left", padx=(8, 0), fill="x", expand=True)

            tk.Label(info, text=r["name"],
                     font=("Consolas", 11, "bold"),
                     fg=ACCENT if is_top else TEXT,
                     bg=CARD, anchor="w").pack(fill="x")
            tk.Label(info, text=f"{r['votes']} votes  ·  ~{r['offset_sec']}s in",
                     font=F_SMALL, fg=MUTED, bg=CARD, anchor="w").pack(fill="x")
            tk.Label(info, text=r["filename"],
                     font=("Consolas", 7), fg=MUTED, bg=CARD, anchor="w").pack(fill="x")

        self._update_status_fp(True, results[0])

    def _show_lyr_results(self, matches, transcribed_text):
        for w in self.lyr_scroll_inner.winfo_children():
            w.destroy()

        trans_box = tk.Text(
            self.lyr_scroll_inner, height=2, font=("Consolas", 8),
            fg=MUTED, bg=CARD, relief="flat", padx=8, pady=4, wrap="word"
        )
        trans_box.pack(fill="x", padx=8, pady=(0, 6))
        trans_box.insert("1.0", f'heard: "{transcribed_text}"')
        trans_box.config(state="disabled")

        if not matches:
            tk.Label(self.lyr_scroll_inner, text="no matches found",
                     font=F_BODY, fg=AMBER, bg=PANEL, pady=14).pack()
            self._update_status_lyr(False)
            return

        MEDALS = ["🥇", "🥈", "🥉", "4.", "5."]

        for i, m in enumerate(matches):
            is_top = (i == 0)
            card = tk.Frame(self.lyr_scroll_inner, bg=CARD,
                            highlightbackground=ACCENT2 if is_top else BORDER,
                            highlightthickness=1)
            card.pack(fill="x", padx=8, pady=(0, 5))

            row = tk.Frame(card, bg=CARD)
            row.pack(fill="x", padx=10, pady=8)

            rank_colors = [ACCENT2, "#b0b0b0", "#cd7f32", MUTED, MUTED]

            # confidence block on the right, packed first (same fix as FP panel)
            right = tk.Frame(row, bg=CARD)
            right.pack(side="right", padx=(6, 0))

            tk.Label(right, text=m["confidence"],
                     font=("Consolas", 13, "bold"),
                     fg=rank_colors[i], bg=CARD).pack(anchor="e")

            pct = m["score"]
            bar_bg = tk.Frame(right, bg=BORDER, width=80, height=4)
            bar_bg.pack(pady=(3, 0))
            bar_bg.pack_propagate(False)
            tk.Frame(bar_bg, bg=rank_colors[i],
                     width=max(2, int(80 * min(pct, 1.0))), height=4).place(x=0, y=0)

            tk.Label(row, text=MEDALS[i], font=("Consolas", 13, "bold"),
                     fg=rank_colors[i], bg=CARD).pack(side="left")

            info = tk.Frame(row, bg=CARD)
            info.pack(side="left", padx=(8, 0), fill="x", expand=True)

            tk.Label(info, text=m["title"],
                     font=("Consolas", 11, "bold"),
                     fg=ACCENT2 if is_top else TEXT,
                     bg=CARD, anchor="w").pack(fill="x")
            tk.Label(info, text=f"{m['artist']}  ·  {m['album']}",
                     font=F_SMALL, fg=MUTED, bg=CARD, anchor="w").pack(fill="x")
            tk.Label(info, text=m["file"],
                     font=("Consolas", 7), fg=MUTED, bg=CARD, anchor="w").pack(fill="x")

            if m["snippet"]:
                snip = m["snippet"][:120].replace("\n", "  ·  ")
                tk.Label(card, text=snip, font=("Consolas", 7), fg=MUTED,
                         bg=CARD, anchor="w", wraplength=380, justify="left"
                         ).pack(fill="x", padx=10, pady=(0, 6))

        self._update_status_lyr(True, matches[0])

    # ── status helpers ─────────────────────────────────────────────────────

    def _update_status_fp(self, found, top=None):
        if found and top:
            msg = (f"fingerprint: matched {top['name']} ({top['votes']} votes)"
                   f"  ·  lyrics: running...")
        else:
            msg = "fingerprint: no match  ·  lyrics: running..."
        self.after(0, lambda: self._set_status(msg, GREEN if found else AMBER))

    def _update_status_lyr(self, found, top=None):
        if found and top:
            self.after(0, lambda: self._set_status(
                f"done  ·  lyrics matched: {top['title']} by {top['artist']}", GREEN))
        else:
            self.after(0, lambda: self._set_status(
                "done  ·  lyrics: no match found", AMBER))

    def _set_status(self, msg, color=MUTED):
        self.status_var.set(msg)
        self.status_lbl.config(fg=color)


if __name__ == "__main__":
    App().mainloop()