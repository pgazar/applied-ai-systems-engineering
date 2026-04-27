"""
RhythmPulse UI — two tabs:
  🎛️  Sliders   – the original preference-based recommender (unchanged)
  🤖  Ask AI    – natural-language agentic interface (new)
"""

from __future__ import annotations

import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from .recommender import load_songs, recommend_songs

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "songs.csv"


# ── Main window ───────────────────────────────────────────────────────────────

class RhythmPulseUI:
    """Tab-based desktop UI for RhythmPulse."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("RhythmPulse 2.0")
        self.root.geometry("900x680")
        self.root.minsize(780, 580)

        self.songs = load_songs(str(DATA_PATH))
        self.genres = sorted({song["genre"] for song in self.songs})
        self.moods = sorted({song["mood"] for song in self.songs})

        # Slider-tab state
        self.genre_var = tk.StringVar(value="pop")
        self.mood_var = tk.StringVar(value="happy")
        self.energy_var = tk.DoubleVar(value=0.80)
        self.valence_var = tk.DoubleVar(value=0.82)
        self.danceability_var = tk.DoubleVar(value=0.78)
        self.acousticness_var = tk.DoubleVar(value=0.20)
        self.tempo_var = tk.IntVar(value=122)
        self.k_var = tk.IntVar(value=5)

        self._build_layout()
        self.update_recommendations()

    # ── Top-level layout ──────────────────────────────────────────────────────

    def _build_layout(self) -> None:
        header = ttk.Frame(self.root, padding=(16, 12, 16, 0))
        header.pack(fill="x")

        ttk.Label(
            header, text="RhythmPulse 2.0", font=("Helvetica", 22, "bold")
        ).pack(anchor="w")
        ttk.Label(
            header,
            text="Use the sliders for precise control, or ask the AI agent in plain English.",
        ).pack(anchor="w", pady=(2, 8))

        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=16, pady=(0, 16))

        # ── Tab 1: Sliders ────────────────────────────────────────────────────
        sliders_frame = ttk.Frame(notebook, padding=12)
        notebook.add(sliders_frame, text="🎛️  Sliders")
        self._build_sliders_tab(sliders_frame)

        # ── Tab 2: Ask AI ─────────────────────────────────────────────────────
        ai_frame = ttk.Frame(notebook, padding=12)
        notebook.add(ai_frame, text="🤖  Ask AI")
        self._build_ai_tab(ai_frame)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1 — Sliders  (original logic, unchanged)
    # ══════════════════════════════════════════════════════════════════════════

    def _build_sliders_tab(self, parent: ttk.Frame) -> None:
        controls = ttk.LabelFrame(parent, text="User Preferences", padding=12)
        controls.pack(fill="x")
        controls.columnconfigure(1, weight=1)
        controls.columnconfigure(3, weight=1)

        self._add_combobox(controls, "Genre", self.genre_var, self.genres, 0, 0)
        self._add_combobox(controls, "Mood", self.mood_var, self.moods, 0, 2)
        self._add_scale(controls, "Energy", self.energy_var, 1, 0)
        self._add_scale(controls, "Valence", self.valence_var, 1, 2)
        self._add_scale(controls, "Danceability", self.danceability_var, 2, 0)
        self._add_scale(controls, "Acousticness", self.acousticness_var, 2, 2)

        ttk.Label(controls, text="Tempo BPM").grid(
            row=3, column=0, sticky="w", padx=(0, 8), pady=(10, 0)
        )
        ttk.Spinbox(
            controls, from_=50, to=200, textvariable=self.tempo_var, width=8
        ).grid(row=3, column=1, sticky="w", pady=(10, 0))

        ttk.Label(controls, text="Top K").grid(
            row=3, column=2, sticky="w", padx=(16, 8), pady=(10, 0)
        )
        ttk.Spinbox(
            controls, from_=1, to=10, textvariable=self.k_var, width=6
        ).grid(row=3, column=3, sticky="w", pady=(10, 0))

        btn_row = ttk.Frame(parent)
        btn_row.pack(fill="x", pady=(10, 8))

        ttk.Button(
            btn_row, text="Get Recommendations", command=self.update_recommendations
        ).pack(side="left")
        ttk.Button(
            btn_row, text="Reset to Pop Profile", command=self.reset_defaults
        ).pack(side="left", padx=(8, 0))

        results_frame = ttk.LabelFrame(parent, text="Recommendations", padding=12)
        results_frame.pack(fill="both", expand=True)

        self.results_text = tk.Text(
            results_frame, wrap="word", font=("Menlo", 12), padx=8, pady=8
        )
        self.results_text.pack(side="left", fill="both", expand=True)

        sb = ttk.Scrollbar(results_frame, orient="vertical",
                           command=self.results_text.yview)
        sb.pack(side="right", fill="y")
        self.results_text.configure(yscrollcommand=sb.set)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2 — Ask AI  (agentic workflow)
    # ══════════════════════════════════════════════════════════════════════════

    def _build_ai_tab(self, parent: ttk.Frame) -> None:
        # ── Instruction banner ────────────────────────────────────────────────
        banner = ttk.LabelFrame(parent, text="How it works", padding=8)
        banner.pack(fill="x", pady=(0, 10))

        ttk.Label(
            banner,
            text=(
                "The AI agent receives your request in plain English, then runs an "
                "agentic loop:\n"
                "  1. Parse your preferences   "
                "2. Rank songs   "
                "3. Evaluate quality   "
                "4. Adjust & retry if needed"
            ),
            justify="left",
        ).pack(anchor="w")

        # ── Input row ─────────────────────────────────────────────────────────
        input_frame = ttk.Frame(parent)
        input_frame.pack(fill="x", pady=(0, 8))
        input_frame.columnconfigure(0, weight=1)

        self._ai_input = ttk.Entry(input_frame, font=("Helvetica", 13))
        self._ai_input.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self._ai_input.insert(0, "I want something chill for late-night studying")
        self._ai_input.bind("<Return>", lambda _e: self._on_ask_ai())

        self._ask_btn = ttk.Button(
            input_frame, text="Ask AI ✦", command=self._on_ask_ai
        )
        self._ask_btn.grid(row=0, column=1)

        # ── Status label ─────────────────────────────────────────────────────
        self._ai_status = tk.StringVar(value="")
        ttk.Label(parent, textvariable=self._ai_status,
                  foreground="#555555").pack(anchor="w", pady=(0, 4))

        # ── Response area ─────────────────────────────────────────────────────
        resp_frame = ttk.LabelFrame(parent, text="Agent Response", padding=12)
        resp_frame.pack(fill="both", expand=True)

        self._ai_output = tk.Text(
            resp_frame, wrap="word", font=("Helvetica", 13),
            padx=10, pady=10, state="disabled"
        )
        self._ai_output.pack(side="left", fill="both", expand=True)

        sb2 = ttk.Scrollbar(resp_frame, orient="vertical",
                             command=self._ai_output.yview)
        sb2.pack(side="right", fill="y")
        self._ai_output.configure(yscrollcommand=sb2.set)

        # Trace area (hidden by default, toggled by "Show trace" checkbox)
        self._show_trace = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            parent, text="Show tool-call trace",
            variable=self._show_trace,
            command=self._toggle_trace,
        ).pack(anchor="w", pady=(6, 0))

        self._trace_frame = ttk.LabelFrame(parent, text="Tool-Call Trace", padding=8)
        # Not packed yet — shown only when checkbox ticked

        self._trace_output = tk.Text(
            self._trace_frame, wrap="word", font=("Menlo", 10),
            padx=6, pady=6, state="disabled", height=8
        )
        self._trace_output.pack(fill="both", expand=True)

        # Store latest trace for toggling
        self._last_trace: list = []

    def _toggle_trace(self) -> None:
        if self._show_trace.get():
            self._trace_frame.pack(fill="x", pady=(6, 0))
            self._refresh_trace()
        else:
            self._trace_frame.pack_forget()

    def _refresh_trace(self) -> None:
        if not self._last_trace:
            return
        lines = []
        for tc in self._last_trace:
            lines.append(f"[iter {tc['iteration']}] {tc['tool']}")
            import json as _json
            lines.append(f"  IN : {_json.dumps(tc['input'])[:120]}")
            out_str = _json.dumps(tc['output'])
            lines.append(f"  OUT: {out_str[:200]}{'…' if len(out_str) > 200 else ''}")
            lines.append("")
        self._trace_output.config(state="normal")
        self._trace_output.delete("1.0", tk.END)
        self._trace_output.insert("1.0", "\n".join(lines))
        self._trace_output.config(state="disabled")

    def _on_ask_ai(self) -> None:
        request = self._ai_input.get().strip()
        if not request:
            return

        # Disable button while running
        self._ask_btn.config(state="disabled", text="Thinking…")
        self._ai_status.set("⏳ Agent is running…")
        self._write_ai_output("", clear=True)

        # Run agent in background thread so the UI stays responsive
        threading.Thread(target=self._run_agent_thread, args=(request,),
                         daemon=True).start()

    def _run_agent_thread(self, request: str) -> None:
        """Runs in a background thread; posts result back to the main thread."""
        try:
            # Lazy import so agent/anthropic are only loaded when the tab is used
            from .agent import MusicRecommenderAgent
            agent = MusicRecommenderAgent(DATA_PATH)
            result = agent.run(request)

            self._last_trace = result["tool_calls"]
            summary = (
                f"✓ {result['iterations']} iterations · "
                f"{len(result['tool_calls'])} tool calls · "
                f"{result['elapsed_s']}s"
            )
            self.root.after(0, self._on_agent_done, result["response"], summary)
        except Exception as exc:  # noqa: BLE001
            self.root.after(
                0,
                self._on_agent_done,
                f"⚠️ Error: {exc}\n\nMake sure ANTHROPIC_API_KEY is set.",
                "Error",
            )

    def _on_agent_done(self, response: str, summary: str) -> None:
        self._write_ai_output(response)
        self._ai_status.set(summary)
        self._ask_btn.config(state="normal", text="Ask AI ✦")
        if self._show_trace.get():
            self._refresh_trace()

    def _write_ai_output(self, text: str, *, clear: bool = True) -> None:
        self._ai_output.config(state="normal")
        if clear:
            self._ai_output.delete("1.0", tk.END)
        self._ai_output.insert(tk.END, text)
        self._ai_output.config(state="disabled")

    # ══════════════════════════════════════════════════════════════════════════
    # Shared helpers (Sliders tab)
    # ══════════════════════════════════════════════════════════════════════════

    def _add_combobox(
        self,
        parent: ttk.Frame,
        label: str,
        variable: tk.StringVar,
        values: list[str],
        row: int,
        column: int,
    ) -> None:
        ttk.Label(parent, text=label).grid(
            row=row, column=column, sticky="w", padx=(0, 8), pady=6
        )
        ttk.Combobox(
            parent, textvariable=variable, values=values, state="readonly"
        ).grid(row=row, column=column + 1, sticky="ew", pady=6)

    def _add_scale(
        self,
        parent: ttk.Frame,
        label: str,
        variable: tk.DoubleVar,
        row: int,
        column: int,
    ) -> None:
        ttk.Label(parent, text=label).grid(
            row=row, column=column, sticky="w", padx=(0, 8), pady=6
        )
        sf = ttk.Frame(parent)
        sf.grid(row=row, column=column + 1, sticky="ew", pady=6)
        sf.columnconfigure(0, weight=1)

        scale = ttk.Scale(sf, variable=variable, from_=0.0, to=1.0, orient="horizontal")
        scale.grid(row=0, column=0, sticky="ew")

        lbl = ttk.Label(sf, width=5)
        lbl.grid(row=0, column=1, padx=(8, 0))

        def _refresh(*_: object) -> None:
            lbl.config(text=f"{variable.get():.2f}")

        variable.trace_add("write", _refresh)
        _refresh()

    def reset_defaults(self) -> None:
        self.genre_var.set("pop")
        self.mood_var.set("happy")
        self.energy_var.set(0.80)
        self.valence_var.set(0.82)
        self.danceability_var.set(0.78)
        self.acousticness_var.set(0.20)
        self.tempo_var.set(122)
        self.k_var.set(5)
        self.update_recommendations()

    def update_recommendations(self) -> None:
        prefs = {
            "genre": self.genre_var.get(),
            "mood": self.mood_var.get(),
            "energy": round(self.energy_var.get(), 2),
            "valence": round(self.valence_var.get(), 2),
            "danceability": round(self.danceability_var.get(), 2),
            "acousticness": round(self.acousticness_var.get(), 2),
            "tempo_bpm": self.tempo_var.get(),
        }
        recommendations = recommend_songs(prefs, self.songs, k=self.k_var.get())

        lines = [
            f"Genre: {prefs['genre']}  |  Mood: {prefs['mood']}",
            (
                f"energy={prefs['energy']:.2f}  valence={prefs['valence']:.2f}  "
                f"dance={prefs['danceability']:.2f}  acoustic={prefs['acousticness']:.2f}  "
                f"tempo={prefs['tempo_bpm']}"
            ),
            "",
        ]
        for i, (song, score, explanation) in enumerate(recommendations, 1):
            lines.append(f"{i}. {song['title']} — {song['artist']}")
            lines.append(f"   Score: {score:.2f} | {song['genre']} | {song['mood']}")
            lines.append(f"   Why: {explanation}")
            lines.append("")

        self.results_text.delete("1.0", tk.END)
        self.results_text.insert("1.0", "\n".join(lines))


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    root = tk.Tk()
    RhythmPulseUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
