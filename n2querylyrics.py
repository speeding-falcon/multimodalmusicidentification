import io
import sys
import json
import pickle
import logging
import tempfile
import threading
import numpy as np
from pathlib import Path

# ── Dependency checks ─────────────────────────────────────────────────────────
missing = []
for pkg, imp in [
    ("openai-whisper",         "whisper"),
    ("sounddevice",            "sounddevice"),
    ("soundfile",              "soundfile"),
    ("sentence-transformers",  "sentence_transformers"),
    ("scikit-learn",           "sklearn"),
    ("scipy",                  "scipy"),
]:
    try:
        __import__(imp)
    except ImportError:
        missing.append(pkg)

if missing:
    sys.exit(
        f"\n❌  Missing packages: {', '.join(missing)}\n"
        f"    pip install {' '.join(missing)}\n"
    )

import whisper
import sounddevice as sd
import soundfile as sf
import scipy.sparse as sp
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.WARNING)

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR    = PROJECT_ROOT / "songlyrics" / "model"
LYRICS_DIR   = PROJECT_ROOT / "songlyrics" / "lyrics"

RECORD_SECONDS = 12
SAMPLE_RATE    = 22050   # Whisper native sample rate


# ─────────────────────────────────────────────────────────────────────────────
# Matcher (loads model artefacts once)
# ─────────────────────────────────────────────────────────────────────────────

class LyricsMatcher:
    def __init__(self):
        self.loaded     = False
        self.embeddings = None
        self.tfidf_mat  = None
        self.vectorizer = None
        self.song_index = None
        self.st_model   = None
        self.config     = {}

    def load(self) -> str | None:
        """Load all model artefacts. Returns error string or None on success."""
        required = [
            MODEL_DIR / "embeddings.npy",
            MODEL_DIR / "tfidf_matrix.npz",
            MODEL_DIR / "tfidf_vectorizer.pkl",
            MODEL_DIR / "song_index.json",
        ]
        for p in required:
            if not p.exists():
                return (
                    f"Model file not found: {p.name}\n\n"
                    "Please run train_lyrics_model.py first."
                )

        self.embeddings = np.load(MODEL_DIR / "embeddings.npy")
        self.tfidf_mat  = sp.load_npz(str(MODEL_DIR / "tfidf_matrix.npz"))

        with open(MODEL_DIR / "tfidf_vectorizer.pkl", "rb") as f:
            self.vectorizer = pickle.load(f)

        with open(MODEL_DIR / "song_index.json", encoding="utf-8") as f:
            self.song_index = json.load(f)

        try:
            with open(MODEL_DIR / "model_config.json") as f:
                self.config = json.load(f)
        except Exception:
            pass

        model_name    = self.config.get("model_name", "all-MiniLM-L6-v2")
        self.st_model = SentenceTransformer(model_name)
        self.loaded   = True
        return None

    def match(self, query_text: str, top_k: int = 5) -> list[dict]:
        """
        Hybrid match: 60% semantic (sentence-transformer cosine) +
                      40% lexical  (TF-IDF cosine).
        Returns top_k results deduplicated by song file.
        """
        if not self.loaded:
            return []

        # ── Semantic score ────────────────────────────────────────────────────
        q_emb = self.st_model.encode(
            [query_text],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0]
        sem_scores = self.embeddings @ q_emb   # cosine (normalised dot-product)

        # ── TF-IDF score ──────────────────────────────────────────────────────
        q_tfidf    = self.vectorizer.transform([query_text])
        # sparse dot → dense
        lex_scores = np.asarray(
            (self.tfidf_mat * q_tfidf.T).todense()
        ).flatten()

        # ── Normalise each to [0, 1] ──────────────────────────────────────────
        def norm(arr):
            mn, mx = arr.min(), arr.max()
            return (arr - mn) / (mx - mn + 1e-9)

        hybrid = 0.6 * norm(sem_scores) + 0.4 * norm(lex_scores)

        # ── Aggregate chunks → one score per unique song file ─────────────────
        song_scores: dict[str, float] = {}
        song_meta:   dict[str, dict]  = {}

        for idx, score in enumerate(hybrid):
            entry = self.song_index[idx]
            fname = entry["file"]
            if fname not in song_scores or score > song_scores[fname]:
                song_scores[fname] = float(score)
                song_meta[fname]   = entry

        ranked = sorted(song_scores.items(), key=lambda x: x[1], reverse=True)

        results = []
        for fname, score in ranked[:top_k]:
            meta = song_meta[fname]
            results.append({
                "file":       fname,
                "title":      meta.get("title",  fname),
                "artist":     meta.get("artist", "Unknown"),
                "album":      meta.get("album",  "Unknown"),
                "score":      score,
                "confidence": f"{score * 100:.1f}%",
                "snippet":    meta.get("snippet", ""),
            })
        return results


# ─────────────────────────────────────────────────────────────────────────────
# GUI
# ─────────────────────────────────────────────────────────────────────────────

class App(tk.Tk):
    # ── Colour palette ────────────────────────────────────────────────────────
    BG       = "#0d0d0f"
    CARD     = "#15151a"
    ACCENT   = "#c8f542"      # electric lime
    ACCENT2  = "#7c5cfc"      # violet
    TEXT     = "#f0f0f0"
    SUBTEXT  = "#888899"
    BORDER   = "#2a2a35"
    SUCCESS  = "#42f5a1"
    WARN     = "#f5a742"
    ERROR    = "#f54242"
    FONT_H   = ("Consolas", 13, "bold")
    FONT_B   = ("Consolas", 11)
    FONT_SM  = ("Consolas", 9)

    def __init__(self):
        super().__init__()
        self.title("🎵  LyricsFinder — AI Song Matcher")
        self.configure(bg=self.BG)
        self.geometry("820x700")
        self.resizable(True, True)
        self.minsize(680, 560)

        self.matcher      = LyricsMatcher()
        self.whisper_model = None
        self.audio_buf    = None
        self._recording   = False
        self._countdown   = 0

        self._build_ui()
        self._load_models_async()

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Title bar ─────────────────────────────────────────────────────────
        hdr = tk.Frame(self, bg=self.BG)
        hdr.pack(fill="x", padx=24, pady=(20, 0))

        tk.Label(
            hdr, text="LYRICS", font=("Consolas", 28, "bold"),
            fg=self.ACCENT, bg=self.BG,
        ).pack(side="left")
        tk.Label(
            hdr, text="FINDER", font=("Consolas", 28, "bold"),
            fg=self.ACCENT2, bg=self.BG,
        ).pack(side="left", padx=(4, 0))
        tk.Label(
            hdr, text="  AI-powered song recognition",
            font=self.FONT_SM, fg=self.SUBTEXT, bg=self.BG,
        ).pack(side="left", pady=(8, 0))

        self._sep()

        # ── Status bar ────────────────────────────────────────────────────────
        self.status_var = tk.StringVar(value="⏳  Loading models …")
        self.status_lbl = tk.Label(
            self, textvariable=self.status_var,
            font=self.FONT_SM, fg=self.SUBTEXT, bg=self.BG, anchor="w"
        )
        self.status_lbl.pack(fill="x", padx=24, pady=(6, 0))

        # ── Controls ──────────────────────────────────────────────────────────
        ctrl = tk.Frame(self, bg=self.BG)
        ctrl.pack(fill="x", padx=24, pady=14)

        self.rec_btn = tk.Button(
            ctrl,
            text="⏺  Record  12s",
            font=self.FONT_H,
            fg=self.BG, bg=self.ACCENT,
            activebackground=self.ACCENT2, activeforeground=self.TEXT,
            relief="flat", cursor="hand2", padx=18, pady=10,
            command=self._on_record,
            state="disabled",
        )
        self.rec_btn.pack(side="left")

        self.file_btn = tk.Button(
            ctrl,
            text="📂  Load audio file",
            font=self.FONT_B,
            fg=self.TEXT, bg=self.CARD,
            activebackground=self.BORDER, activeforeground=self.ACCENT,
            relief="flat", cursor="hand2", padx=14, pady=10,
            command=self._on_load_file,
            state="disabled",
        )
        self.file_btn.pack(side="left", padx=(10, 0))

        self.timer_lbl = tk.Label(
            ctrl, text="", font=("Consolas", 22, "bold"),
            fg=self.ACCENT, bg=self.BG
        )
        self.timer_lbl.pack(side="left", padx=(18, 0))

        # ── Transcription box ─────────────────────────────────────────────────
        self._section_label("TRANSCRIBED TEXT")

        tf = tk.Frame(self, bg=self.BORDER, bd=0)
        tf.pack(fill="x", padx=24, pady=(0, 8))

        self.trans_box = tk.Text(
            tf, height=3, font=self.FONT_B,
            fg=self.TEXT, bg=self.CARD,
            insertbackground=self.ACCENT,
            relief="flat", padx=10, pady=8,
            wrap="word",
        )
        self.trans_box.pack(fill="x", padx=1, pady=1)
        self.trans_box.insert("1.0", "Transcription will appear here after recording …")
        self.trans_box.config(state="disabled")

        # Manual query entry
        mq = tk.Frame(self, bg=self.BG)
        mq.pack(fill="x", padx=24, pady=(0, 10))

        tk.Label(
            mq, text="Or type lyrics manually:", font=self.FONT_SM,
            fg=self.SUBTEXT, bg=self.BG
        ).pack(side="left")

        self.manual_entry = tk.Entry(
            mq, font=self.FONT_B, fg=self.TEXT, bg=self.CARD,
            insertbackground=self.ACCENT, relief="flat",
        )
        self.manual_entry.pack(side="left", fill="x", expand=True, padx=(8, 8))

        tk.Button(
            mq, text="Search",
            font=self.FONT_SM, fg=self.BG, bg=self.ACCENT2,
            relief="flat", cursor="hand2", padx=10, pady=4,
            command=self._search_manual,
        ).pack(side="left")

        # ── Results ───────────────────────────────────────────────────────────
        self._section_label("TOP MATCHES")

        res_frame = tk.Frame(self, bg=self.BG)
        res_frame.pack(fill="both", expand=True, padx=24, pady=(0, 20))

        # Scrollable canvas
        canvas = tk.Canvas(res_frame, bg=self.BG, bd=0, highlightthickness=0)
        sb     = tk.Scrollbar(res_frame, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)

        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        self.results_inner = tk.Frame(canvas, bg=self.BG)
        self._canvas_window = canvas.create_window(
            (0, 0), window=self.results_inner, anchor="nw"
        )

        self.results_inner.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.bind(
            "<Configure>",
            lambda e: canvas.itemconfig(self._canvas_window, width=e.width)
        )
        canvas.bind_all("<MouseWheel>",
                        lambda e: canvas.yview_scroll(-1 * (e.delta // 120), "units"))

        self._show_placeholder()

    def _sep(self):
        tk.Frame(self, bg=self.BORDER, height=1).pack(fill="x", padx=24, pady=(10, 0))

    def _section_label(self, text):
        tk.Label(
            self, text=text, font=("Consolas", 9, "bold"),
            fg=self.SUBTEXT, bg=self.BG, anchor="w"
        ).pack(fill="x", padx=24, pady=(8, 4))

    def _show_placeholder(self):
        for w in self.results_inner.winfo_children():
            w.destroy()
        tk.Label(
            self.results_inner,
            text="No results yet.\nRecord a clip or type lyrics above to find matches.",
            font=self.FONT_B, fg=self.SUBTEXT, bg=self.BG,
            justify="center", pady=30
        ).pack()

    # ── Model loading (background thread) ────────────────────────────────────

    def _load_models_async(self):
        def _load():
            # Load lyrics matcher
            err = self.matcher.load()
            if err:
                self.after(0, lambda: self._set_status(f"⚠  {err}", self.WARN))
                return

            # Load Whisper
            self.after(0, lambda: self._set_status(
                "⏳  Loading Whisper model …", self.SUBTEXT))
            try:
                self.whisper_model = whisper.load_model("base")
            except Exception as e:
                self.after(0, lambda: self._set_status(
                    f"❌  Whisper load failed: {e}", self.ERROR))
                return

            songs = len(set(e["file"] for e in self.matcher.song_index))
            self.after(0, lambda: (
                self._set_status(
                    f"✔  Ready — {songs} songs indexed  |  "
                    f"Model: {self.matcher.config.get('model_name', '?')}",
                    self.SUCCESS
                ),
                self.rec_btn.config(state="normal"),
                self.file_btn.config(state="normal"),
            ))

        threading.Thread(target=_load, daemon=True).start()

    # ── Recording ─────────────────────────────────────────────────────────────

    def _on_record(self):
        if self._recording:
            return
        self._recording = True
        self.rec_btn.config(state="disabled", text="⏺  Recording …", bg=self.ERROR)
        self._set_status("🎙  Recording … sing or play the song!", self.ERROR)
        self._countdown = RECORD_SECONDS
        self._tick()
        threading.Thread(target=self._do_record, daemon=True).start()

    def _tick(self):
        if self._countdown > 0:
            self.timer_lbl.config(text=f"{self._countdown}s")
            self._countdown -= 1
            self.after(1000, self._tick)
        else:
            self.timer_lbl.config(text="")

    def _do_record(self):
        frames = sd.rec(
            int(RECORD_SECONDS * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
        )
        sd.wait()
        self.audio_buf = frames.flatten()
        self.after(0, self._on_record_done)

    def _on_record_done(self):
        self._recording = False
        self.rec_btn.config(state="normal", text="⏺  Record  12s", bg=self.ACCENT)
        self._set_status("⚙  Transcribing …", self.ACCENT)
        threading.Thread(target=self._transcribe_and_match, daemon=True).start()

    # ── File loading ──────────────────────────────────────────────────────────

    def _on_load_file(self):
        path = filedialog.askopenfilename(
            title="Select audio clip",
            filetypes=[("Audio files", "*.mp3 *.wav *.flac *.ogg *.m4a *.aac"),
                       ("All files", "*.*")]
        )
        if not path:
            return
        self._set_status(f"⚙  Loading {Path(path).name} …", self.ACCENT)
        threading.Thread(
            target=self._transcribe_and_match,
            args=(path,), daemon=True
        ).start()

    # ── Transcription & matching ──────────────────────────────────────────────

    def _transcribe_and_match(self, file_path=None):
        try:
            if file_path:
                result = self.whisper_model.transcribe(str(file_path))
            else:
                # Write buffer to temp wav
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp_path = tmp.name
                sf.write(tmp_path, self.audio_buf, SAMPLE_RATE)
                result = self.whisper_model.transcribe(tmp_path)
                Path(tmp_path).unlink(missing_ok=True)

            text = result.get("text", "").strip()
            lang = result.get("language", "?")

            if not text:
                self.after(0, lambda: self._set_status(
                    "⚠  No speech detected. Try again.", self.WARN))
                return

            self.after(0, lambda: self._update_transcription(text, lang))

            matches = self.matcher.match(text, top_k=5)
            self.after(0, lambda: self._show_results(matches, text))

        except Exception as e:
            self.after(0, lambda: (
                self._set_status(f"❌  Error: {e}", self.ERROR),
                messagebox.showerror("Error", str(e))
            ))

    def _search_manual(self):
        text = self.manual_entry.get().strip()
        if not text:
            return
        self._update_transcription(text, "manual")
        self._set_status("⚙  Matching …", self.ACCENT)
        def _run():
            matches = self.matcher.match(text, top_k=5)
            self.after(0, lambda: self._show_results(matches, text))
        threading.Thread(target=_run, daemon=True).start()

    # ── Result rendering ──────────────────────────────────────────────────────

    def _update_transcription(self, text, lang):
        self.trans_box.config(state="normal")
        self.trans_box.delete("1.0", "end")
        self.trans_box.insert("1.0", text)
        self.trans_box.config(state="disabled")
        self._set_status(f"✔  Transcribed ({lang}) — showing top matches", self.SUCCESS)

    def _show_results(self, matches, query_text):
        for w in self.results_inner.winfo_children():
            w.destroy()

        if not matches:
            tk.Label(
                self.results_inner,
                text="No matches found. Make sure the model is trained on relevant lyrics.",
                font=self.FONT_B, fg=self.WARN, bg=self.BG, pady=20
            ).pack()
            return

        MEDAL = ["🥇", "🥈", "🥉", "  4.", "  5."]

        for i, m in enumerate(matches):
            card = tk.Frame(
                self.results_inner,
                bg=self.CARD, bd=0,
                highlightbackground=self.BORDER if i > 0 else self.ACCENT,
                highlightthickness=1 if i == 0 else 1,
            )
            card.pack(fill="x", pady=(0 if i > 0 else 0, 6))

            top = tk.Frame(card, bg=self.CARD)
            top.pack(fill="x", padx=14, pady=(12, 4))

            rank_color = [self.ACCENT, "#c0c0c0", "#cd7f32", self.SUBTEXT, self.SUBTEXT][i]
            tk.Label(
                top, text=MEDAL[i], font=("Consolas", 14, "bold"),
                fg=rank_color, bg=self.CARD
            ).pack(side="left")

            title_frame = tk.Frame(top, bg=self.CARD)
            title_frame.pack(side="left", padx=(8, 0), fill="x", expand=True)

            tk.Label(
                title_frame, text=m["title"],
                font=("Consolas", 13, "bold"), fg=self.TEXT, bg=self.CARD,
                anchor="w"
            ).pack(fill="x")

            tk.Label(
                title_frame,
                text=f"{m['artist']}  ·  {m['album']}  ·  {m['file']}",
                font=self.FONT_SM, fg=self.SUBTEXT, bg=self.CARD, anchor="w"
            ).pack(fill="x")

            # Confidence bar
            bar_frame = tk.Frame(top, bg=self.CARD)
            bar_frame.pack(side="right", padx=(10, 0))

            tk.Label(
                bar_frame, text=m["confidence"],
                font=("Consolas", 14, "bold"), fg=rank_color, bg=self.CARD
            ).pack()

            pct    = m["score"]
            bar_w  = 80
            filled = int(bar_w * min(pct, 1.0))
            bar_bg = tk.Frame(bar_frame, bg=self.BORDER, width=bar_w, height=6)
            bar_bg.pack(pady=(2, 0))
            bar_bg.pack_propagate(False)
            tk.Frame(bar_bg, bg=rank_color, width=filled, height=6).place(x=0, y=0)

            # Snippet
            if m["snippet"]:
                snip = m["snippet"][:160].replace("\n", "  ·  ")
                tk.Label(
                    card, text=snip,
                    font=self.FONT_SM, fg=self.SUBTEXT, bg=self.CARD,
                    anchor="w", wraplength=700, justify="left"
                ).pack(fill="x", padx=14, pady=(0, 10))

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _set_status(self, msg, color=None):
        self.status_var.set(msg)
        self.status_lbl.config(fg=color or self.SUBTEXT)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = App()
    app.mainloop()