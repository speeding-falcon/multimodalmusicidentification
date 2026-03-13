"""
shazam_query_gui.py — Shazam-Style Song Identifier GUI
=======================================================
Records a 12-second clip (or loads a file), computes its spectral peak
constellation, generates hashes, and queries the pre-built hash table.

Matching uses COHERENT TIME-OFFSET VOTING — the same mechanism as Shazam:
  For each hash hit (song_id, t_db), compute offset = t_db - t_query.
  The correct song will have hundreds of hits all sharing the SAME offset
  (because the query is a time-shifted excerpt of the database recording).
  Wrong songs produce scattered, incoherent offsets that don't cluster.

The song with the largest single-offset vote count wins.

Install:
    pip install librosa numpy scipy sounddevice soundfile

Usage:
    python shazam_query_gui.py
"""

import sys, json, pickle, threading, time
import numpy as np
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
from collections import defaultdict

missing = []
for pkg, imp in [("librosa","librosa"),("scipy","scipy"),
                 ("sounddevice","sounddevice"),("soundfile","soundfile")]:
    try: __import__(imp)
    except ImportError: missing.append(pkg)
if missing:
    sys.exit(f"\n❌  pip install {' '.join(missing)}\n")

import librosa
import sounddevice as sd
import soundfile as sf
from scipy.ndimage import maximum_filter, generate_binary_structure, iterate_structure

PROJECT_ROOT = Path(__file__).resolve().parent
DB_DIR       = PROJECT_ROOT / "peak_db"
HASHTABLE    = DB_DIR / "hashtable.pkl"
SONG_INDEX   = DB_DIR / "song_index.json"
DB_STATS     = DB_DIR / "db_stats.json"

RECORD_SECONDS = 12
SR             = 22050
N_FFT          = 4096
HOP_LENGTH     = 512

PEAK_NEIGHBOURHOOD = 20
MIN_AMP_DB         = -40
DT_MIN             = 2
DT_MAX             = 200
FAN_OUT            = 15

# Colours
BG      = "#0e0e12"
PANEL   = "#16161e"
CARD    = "#1e1e2a"
BORDER  = "#2e2e3e"
ACCENT  = "#00d4aa"
RED     = "#ff4560"
AMBER   = "#ffa726"
TEXT    = "#e8e8f0"
MUTED   = "#5a5a72"
WHITE   = "#ffffff"
GREEN   = "#69f0ae"

F_TITLE = ("Consolas", 12, "bold")
F_BODY  = ("Consolas", 10)
F_SMALL = ("Consolas", 9)
F_BIG   = ("Consolas", 32, "bold")


# ─────────────────────────────────────────────────────────────────────────────
# Fingerprinting (same as build_fingerprint_db.py)
# ─────────────────────────────────────────────────────────────────────────────

def compute_spectrogram(y: np.ndarray) -> np.ndarray:
    S    = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    return S_db


def get_peaks(S_db: np.ndarray) -> list[tuple[int, int]]:
    struct    = generate_binary_structure(2, 1)
    struct    = iterate_structure(struct, PEAK_NEIGHBOURHOOD)
    local_max = (maximum_filter(S_db, footprint=struct) == S_db)
    above_t   = S_db > MIN_AMP_DB
    bg        = (S_db == S_db.min())
    mask      = local_max & above_t & ~bg
    fi, ti    = np.where(mask)
    return sorted(zip(ti.tolist(), fi.tolist()))


def generate_hashes(peaks: list[tuple[int, int]]) -> list[tuple[int, int]]:
    hashes = []
    n      = len(peaks)
    for i, (t1, f1) in enumerate(peaks):
        found = 0
        for j in range(i + 1, n):
            t2, f2 = peaks[j]
            dt     = t2 - t1
            if dt < DT_MIN: continue
            if dt > DT_MAX: break
            h = (int(f1) << 24) | (int(f2) << 10) | int(min(dt, 1023))
            hashes.append((h, t1))
            found += 1
            if found >= FAN_OUT:
                break
    return hashes


def fingerprint_audio(y: np.ndarray) -> list[tuple[int, int]]:
    S_db   = compute_spectrogram(y)
    peaks  = get_peaks(S_db)
    hashes = generate_hashes(peaks)
    return hashes


# ─────────────────────────────────────────────────────────────────────────────
# Matcher — coherent time-offset voting
# ─────────────────────────────────────────────────────────────────────────────

class ShazamMatcher:
    def __init__(self):
        self.hash_table  = None
        self.song_index  = None
        self.loaded      = False
        self.error       = None
        self.stats       = {}

    def load(self):
        try:
            if not HASHTABLE.exists():
                self.error = f"hashtable.pkl not found.\nRun build_fingerprint_db.py first."
                return
            if not SONG_INDEX.exists():
                self.error = f"song_index.json not found.\nRun build_fingerprint_db.py first."
                return

            with open(HASHTABLE, "rb") as f:
                self.hash_table = pickle.load(f)
            with open(SONG_INDEX, "r", encoding="utf-8") as f:
                raw = json.load(f)
                # json keys are strings — convert to int
                self.song_index = {int(k): v for k, v in raw.items()}
            if DB_STATS.exists():
                with open(DB_STATS) as f:
                    self.stats = json.load(f)

            self.loaded = True

        except Exception as e:
            self.error = str(e)

    def match(self, query_audio: np.ndarray,
              top_k: int = 5) -> tuple[list[dict], dict]:
        """
        Returns (results, debug_info).

        results: list of dicts sorted by coherent hit count:
          {song_id, name, filename, votes, offset_frame, confidence_pct}

        debug_info: diagnostics for display
        """
        if not self.loaded:
            return [], {}

        t0 = time.time()

        # Step 1: fingerprint the query
        query_hashes = fingerprint_audio(query_audio)
        n_query_hashes = len(query_hashes)

        if n_query_hashes == 0:
            return [], {"error": "No peaks found — audio may be silent"}

        # Step 2: look up each hash, collect (song_id, offset) pairs
        # offset = t_in_database - t_in_query
        # The correct song will produce many hits at the SAME offset
        #
        # Data structure: matches[song_id][offset] = vote_count
        matches: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))

        hits_total = 0
        for h, t_query in query_hashes:
            if h in self.hash_table:
                for (song_id, t_db) in self.hash_table[h]:
                    offset = t_db - t_query
                    matches[song_id][offset] += 1
                    hits_total += 1

        if not matches:
            return [], {
                "query_hashes": n_query_hashes,
                "hits": 0,
                "elapsed": round(time.time() - t0, 3),
            }

        # Step 3: for each song, find the single best offset (max coherent votes)
        results = []
        for song_id, offset_votes in matches.items():
            best_offset = max(offset_votes, key=offset_votes.get)
            best_votes  = offset_votes[best_offset]

            # Confidence: coherent votes as fraction of query hashes
            conf = min(best_votes / max(n_query_hashes, 1) * 100, 100.0)

            song_info = self.song_index.get(song_id, {})
            results.append({
                "song_id":      song_id,
                "name":         song_info.get("name", f"Song {song_id}"),
                "filename":     song_info.get("filename", ""),
                "votes":        best_votes,
                "offset_frame": best_offset,
                "offset_sec":   round(best_offset * HOP_LENGTH / SR, 1),
                "confidence":   round(conf, 1),
                "total_offsets": len(offset_votes),
            })

        results.sort(key=lambda x: x["votes"], reverse=True)

        elapsed = time.time() - t0
        debug = {
            "query_hashes":  n_query_hashes,
            "songs_hit":     len(matches),
            "total_hits":    hits_total,
            "elapsed_ms":    round(elapsed * 1000),
        }

        return results[:top_k], debug


# ─────────────────────────────────────────────────────────────────────────────
# GUI
# ─────────────────────────────────────────────────────────────────────────────

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Acoustic Fingerprint Identifier")
        self.configure(bg=BG)
        self.geometry("700x780")
        self.minsize(580, 640)
        self.resizable(True, True)

        self.matcher    = ShazamMatcher()
        self._recording = False
        self._audio_buf = None
        self._countdown = 0

        self._build_ui()
        threading.Thread(target=self._load_db, daemon=True).start()

    # ── UI ────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Header ────────────────────────────────────────────────────────────
        hdr = tk.Frame(self, bg=BG)
        hdr.pack(fill="x", padx=22, pady=(18, 0))

        tk.Label(hdr, text="AUDIOFI", font=("Consolas", 22, "bold"),
                 fg=ACCENT, bg=BG).pack(side="left")
        tk.Label(hdr, text="  acoustic fingerprint",
                 font=F_SMALL, fg=MUTED, bg=BG).pack(side="left", pady=(5, 0))

        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=22, pady=(10, 0))

        # ── Status ────────────────────────────────────────────────────────────
        self.status_var = tk.StringVar(value="⌛  Loading database …")
        self.status_lbl = tk.Label(self, textvariable=self.status_var,
                                   font=F_SMALL, fg=MUTED, bg=BG, anchor="w")
        self.status_lbl.pack(fill="x", padx=22, pady=(6, 0))

        # ── Big countdown ─────────────────────────────────────────────────────
        self.countdown_lbl = tk.Label(self, text="", font=F_BIG,
                                      fg=RED, bg=BG)
        self.countdown_lbl.pack(pady=(6, 0))

        # ── Buttons ───────────────────────────────────────────────────────────
        bf = tk.Frame(self, bg=BG)
        bf.pack(fill="x", padx=22, pady=12)

        self.rec_btn = tk.Button(
            bf, text="⏺  Record  12s",
            font=F_TITLE, fg=BG, bg=ACCENT,
            activebackground=RED, activeforeground=WHITE,
            relief="flat", cursor="hand2",
            padx=18, pady=10,
            command=self._on_record,
            state="disabled",
        )
        self.rec_btn.pack(side="left")

        self.file_btn = tk.Button(
            bf, text="📂  Load File",
            font=F_BODY, fg=TEXT, bg=CARD,
            activebackground=BORDER,
            relief="flat", cursor="hand2",
            padx=12, pady=10,
            command=self._on_load_file,
            state="disabled",
        )
        self.file_btn.pack(side="left", padx=(10, 0))

        # DB info label (right side)
        self.db_lbl = tk.Label(bf, text="", font=F_SMALL, fg=MUTED, bg=BG)
        self.db_lbl.pack(side="right")

        # ── Debug stats strip ─────────────────────────────────────────────────
        self.debug_var = tk.StringVar(value="")
        tk.Label(self, textvariable=self.debug_var,
                 font=("Consolas", 8), fg=MUTED, bg=BG, anchor="w"
                 ).pack(fill="x", padx=22)

        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=22, pady=(8, 0))

        # ── Results label ─────────────────────────────────────────────────────
        tk.Label(self, text="RESULTS",
                 font=("Consolas", 9, "bold"), fg=MUTED, bg=BG, anchor="w"
                 ).pack(fill="x", padx=22, pady=(8, 4))

        # ── Scrollable results ────────────────────────────────────────────────
        outer = tk.Frame(self, bg=BG)
        outer.pack(fill="both", expand=True, padx=22, pady=(0, 18))

        canvas = tk.Canvas(outer, bg=BG, bd=0, highlightthickness=0)
        sb     = tk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        self.res_frame = tk.Frame(canvas, bg=BG)
        self._rwin = canvas.create_window((0, 0), window=self.res_frame, anchor="nw")
        self.res_frame.bind("<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>",
            lambda e: canvas.itemconfig(self._rwin, width=e.width))
        canvas.bind_all("<MouseWheel>",
            lambda e: canvas.yview_scroll(-1*(e.delta//120), "units"))

        self._show_placeholder()

    def _show_placeholder(self):
        for w in self.res_frame.winfo_children():
            w.destroy()
        tk.Label(self.res_frame,
                 text="Record a 12-second clip or load an audio file.",
                 font=F_BODY, fg=MUTED, bg=BG, pady=20).pack()

    # ── DB loading ────────────────────────────────────────────────────────────

    def _load_db(self):
        self.matcher.load()
        if self.matcher.error:
            self.after(0, lambda: (
                self._set_status(f"⚠  {self.matcher.error}", AMBER),
            ))
            return

        n_songs  = len(self.matcher.song_index)
        n_hashes = len(self.matcher.hash_table)
        self.after(0, lambda: (
            self._set_status(f"✔  Database loaded — {n_songs} songs, "
                             f"{n_hashes:,} unique hashes", GREEN),
            self.db_lbl.config(
                text=f"{n_songs} songs  ·  {n_hashes:,} hashes"),
            self.rec_btn.config(state="normal"),
            self.file_btn.config(state="normal"),
        ))

    # ── Recording ─────────────────────────────────────────────────────────────

    def _on_record(self):
        if self._recording:
            return
        self._recording = True
        self.rec_btn.config(state="disabled", text="⏺  Recording …", bg=RED)
        self._set_status("🎙  Recording — play the song near your microphone!", RED)
        self._show_placeholder()
        self.debug_var.set("")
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
        frames = sd.rec(int(RECORD_SECONDS * SR),
                        samplerate=SR, channels=1, dtype="float32")
        sd.wait()
        self._audio_buf = frames.flatten()
        self.after(0, self._on_record_done)

    def _on_record_done(self):
        self._recording = False
        self.rec_btn.config(state="normal", text="⏺  Record  12s", bg=ACCENT)
        self._set_status("⚙  Matching fingerprint …", ACCENT)
        threading.Thread(target=self._run_query, daemon=True).start()

    # ── File loading ──────────────────────────────────────────────────────────

    def _on_load_file(self):
        path = filedialog.askopenfilename(
            title="Select audio clip",
            filetypes=[("Audio","*.mp3 *.wav *.flac *.ogg *.m4a *.aac"),
                       ("All","*.*")]
        )
        if not path:
            return
        self._set_status(f"⚙  Loading {Path(path).name} …", ACCENT)
        self._show_placeholder()
        self.debug_var.set("")
        threading.Thread(target=self._load_and_query, args=(path,),
                         daemon=True).start()

    def _load_and_query(self, path):
        try:
            y, _ = librosa.load(str(path), sr=SR, mono=True,
                                duration=RECORD_SECONDS)
            self._audio_buf = y
            self._run_query()
        except Exception as e:
            self.after(0, lambda: (
                self._set_status(f"❌  Load error: {e}", RED),
                messagebox.showerror("Error", str(e)),
            ))

    # ── Query ─────────────────────────────────────────────────────────────────

    def _run_query(self):
        try:
            results, debug = self.matcher.match(self._audio_buf, top_k=5)

            debug_str = (
                f"query hashes: {debug.get('query_hashes','?')}  ·  "
                f"songs hit: {debug.get('songs_hit','?')}  ·  "
                f"total hits: {debug.get('total_hits','?')}  ·  "
                f"elapsed: {debug.get('elapsed_ms','?')} ms"
            )

            if results:
                best = results[0]
                msg  = (f"✔  Matched: {best['name']}  "
                        f"({best['votes']} coherent votes  "
                        f"·  ~{best['offset_sec']}s into song)")
                col  = GREEN
            else:
                msg  = "✘  No match found — try recording again"
                col  = AMBER

            self.after(0, lambda: (
                self._set_status(msg, col),
                self.debug_var.set(debug_str),
                self._show_results(results, debug),
            ))

        except Exception as e:
            self.after(0, lambda: (
                self._set_status(f"❌  Error: {e}", RED),
                messagebox.showerror("Query Error", str(e)),
            ))

    # ── Results display ───────────────────────────────────────────────────────

    def _show_results(self, results: list[dict], debug: dict):
        for w in self.res_frame.winfo_children():
            w.destroy()

        if not results:
            tk.Label(self.res_frame, text="No match found.",
                     font=F_BODY, fg=AMBER, bg=BG, pady=14).pack()
            return

        MEDALS = ["🥇", "🥈", "🥉", "4.", "5."]
        M_COL  = [AMBER, "#b0b0b0", "#cd7f32", MUTED, MUTED]

        # Find max votes for relative bar scaling
        max_votes = max(r["votes"] for r in results)

        for i, r in enumerate(results):
            is_top = (i == 0)

            card = tk.Frame(self.res_frame, bg=CARD,
                            highlightbackground=ACCENT if is_top else BORDER,
                            highlightthickness=1)
            card.pack(fill="x", pady=(0, 6))

            inner = tk.Frame(card, bg=CARD)
            inner.pack(fill="x", padx=14, pady=10)

            # Medal
            tk.Label(inner, text=MEDALS[i],
                     font=("Consolas", 15, "bold"),
                     fg=M_COL[i], bg=CARD).pack(side="left")

            # Song info
            info = tk.Frame(inner, bg=CARD)
            info.pack(side="left", padx=(12,0), fill="x", expand=True)

            name_color = ACCENT if is_top else TEXT
            tk.Label(info, text=r["name"],
                     font=F_TITLE, fg=name_color,
                     bg=CARD, anchor="w").pack(fill="x")

            detail = (f"{r['votes']} coherent votes  ·  "
                      f"match at ~{r['offset_sec']}s into song  ·  "
                      f"{r['total_offsets']} unique offsets")
            tk.Label(info, text=detail,
                     font=F_SMALL, fg=MUTED,
                     bg=CARD, anchor="w").pack(fill="x")

            tk.Label(info, text=r["filename"],
                     font=("Consolas", 8), fg=MUTED,
                     bg=CARD, anchor="w").pack(fill="x")

            # Votes bar + confidence
            right = tk.Frame(inner, bg=CARD)
            right.pack(side="right")

            conf_col = (GREEN if r["confidence"] > 20 else
                        AMBER if r["confidence"] > 8 else RED)

            tk.Label(right, text=f"{r['votes']}",
                     font=("Consolas", 18, "bold"),
                     fg=conf_col, bg=CARD).pack(anchor="e")
            tk.Label(right, text="votes",
                     font=("Consolas", 8), fg=MUTED,
                     bg=CARD).pack(anchor="e")

            # Relative bar (votes / max_votes)
            pct = r["votes"] / max(max_votes, 1) * 100
            bar_bg = tk.Frame(right, bg=BORDER, width=100, height=5)
            bar_bg.pack(pady=(4, 0))
            bar_bg.pack_propagate(False)
            filled = max(2, int(pct))
            tk.Frame(bar_bg, bg=conf_col,
                     width=filled, height=5).place(x=0, y=0)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _set_status(self, msg, color=MUTED):
        def _u():
            self.status_var.set(msg)
            self.status_lbl.config(fg=color)
        self.after(0, _u)


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    App().mainloop()