# pyright: basic
"""Tk desktop interface for the ringtone fingerprinting prototype."""

import threading
import time
from pathlib import Path
from typing import Any
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import sounddevice as sd  # pyright: ignore[reportMissingTypeStubs]  # Runtime API has no discoverable Pylance stubs.
import soundfile as sf  # pyright: ignore[reportMissingTypeStubs]  # Runtime API has no discoverable Pylance stubs.

from .audio import load_audio, prepare_audio
from .config import (
    APP_NAME,
    NOISE_SECONDS,
    RECORD_SECONDS,
    RECORDINGS_DIR,
    SAMPLE_RATE,
)
from .fingerprint import accepted_match, extract_fingerprint, match_fingerprints
from .library import add_audio, load_library
from .models import AudioFeatures, Library, MatchResult

BG = "#0b1020"
PANEL = "#111a2d"
PANEL_2 = "#162238"
TEXT = "#eef3ff"
MUTED = "#8290a7"
ACCENT = "#60e5c2"
BLUE = "#77a8ff"
ORANGE = "#ffbe72"
MATCH_COLOR = "#ffd166"


class RingtoneApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_NAME)
        self.root.geometry("1500x940")
        self.root.minsize(1120, 720)
        self.root.configure(bg=BG)
        self.library: Library = load_library()
        self.current_view: str = "Overview"
        self.busy: bool = False
        self.live_samples: np.ndarray = np.array([], dtype=np.float32)
        self.live_features: AudioFeatures | None = None
        self.reference_samples: np.ndarray = np.array([], dtype=np.float32)
        self.reference_features: AudioFeatures | None = None
        self.last_result: MatchResult | None = None
        self.last_results: list[MatchResult] = []
        self.matched_constellation_pairs: list[tuple[int, int, int, int, int, int, int, int]] = []
        self.performance_history: list[dict[str, float]] = []
        self.last_match_seconds: float = 0.0
        self.devices: list[tuple[int, str, float, int]] = []
        self.spectrogram_zoom: dict[str, float] = {"live": 1.0, "reference": 1.0}
        self.audio_selection: dict[str, tuple[float, float]] = {"live": (0.0, 1.0), "reference": (0.0, 1.0)}
        self.selection_active: dict[str, bool] = {"live": False, "reference": False}
        self.selection_drag: tuple[str, float] | None = None
        self._style()
        self._build()
        self._refresh_library()

    def _style(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox", fieldbackground=PANEL_2, background=PANEL_2,
                        foreground=TEXT, arrowcolor=ACCENT, bordercolor=PANEL_2)

    def _build(self):
        shell = tk.Frame(self.root, bg=BG)
        shell.pack(fill="both", expand=True)
        self.sidebar = tk.Frame(shell, bg="#0e1728", width=222)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)
        tk.Label(self.sidebar, text="◉  Ring-A-ton", bg="#0e1728", fg=ACCENT,
                 font=("Segoe UI", 16, "bold")).pack(anchor="w", padx=23, pady=(27, 4))
        tk.Label(self.sidebar, text="AUDIO FINGERPRINT LAB", bg="#0e1728", fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=25, pady=(0, 34))
        self.nav_buttons: dict[str, tk.Button] = {}
        for name, glyph in (("Overview", "◫"), ("Analysis", "⌁"), ("Performance", "◷")):
            button = tk.Button(self.sidebar, text=f"  {glyph}    {name}", anchor="w",
                               command=lambda n=name: self._navigate(n), relief="flat", bd=0,
                               padx=16, pady=13, font=("Segoe UI", 10, "bold"),
                               bg="#0e1728", fg=MUTED, activebackground=PANEL_2,
                               activeforeground=TEXT, cursor="hand2")
            button.pack(fill="x", padx=12, pady=2)
            self.nav_buttons[name] = button
        tk.Frame(self.sidebar, bg="#223047", height=1).pack(fill="x", padx=20, pady=20)
        tk.Label(self.sidebar, text="FINGERPRINT ENGINE", bg="#0e1728", fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=23)
        tk.Label(self.sidebar, text="CONSTELLATION MAP\nSTFT  ·  PEAK PAIRS  ·  OFFSET VOTE",
                 bg="#0e1728", fg="#b1bfd2", justify="left", font=("Segoe UI", 8),
                 ).pack(anchor="w", padx=23, pady=11)
        self.library_count = tk.Label(self.sidebar, text="0 reference tracks", bg="#0e1728",
                                      fg=MUTED, font=("Segoe UI", 9))
        self.library_count.pack(side="bottom", anchor="w", padx=23, pady=24)

        content_shell = tk.Frame(shell, bg=BG)
        content_shell.pack(side="left", fill="both", expand=True, padx=30, pady=24)
        self.page_scroll = tk.Canvas(content_shell, bg=BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(content_shell, orient="vertical", command=self.page_scroll.yview)
        self.page_scroll.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.page_scroll.pack(side="left", fill="both", expand=True)
        content = tk.Frame(self.page_scroll, bg=BG)
        self.page_content = content
        self.page_window = self.page_scroll.create_window((0, 0), window=content, anchor="nw")
        content.bind("<Configure>", lambda _event: self.page_scroll.configure(
            scrollregion=self.page_scroll.bbox("all")))
        self.page_scroll.bind("<Configure>", lambda event: self.page_scroll.itemconfigure(
            self.page_window, width=event.width))
        self.page_scroll.bind_all("<MouseWheel>", self._scroll_page)
        top = tk.Frame(content, bg=BG)
        top.pack(fill="x", pady=(0, 21))
        heading = tk.Frame(top, bg=BG)
        heading.pack(side="left")
        self.page_title = tk.Label(heading, text="Live identification", bg=BG, fg=TEXT,
                                   font=("Segoe UI", 23, "bold"))
        self.page_title.pack(anchor="w")
        tk.Label(heading, text="Capture a ringtone and find its fingerprint in your library.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(anchor="w", pady=(4, 0))
        actions = tk.Frame(top, bg=BG)
        actions.pack(side="right", anchor="center")
        self.input_combo = ttk.Combobox(actions, width=42, state="readonly")
        self.input_combo.pack(side="left", padx=(0, 9), ipady=7)
        tk.Button(actions, text="↻", command=self._refresh_devices, relief="flat", bd=0,
                  bg=PANEL, fg=TEXT, font=("Segoe UI", 12), padx=12, pady=6,
                  cursor="hand2").pack(side="left", padx=(0, 9))
        self.record_button = tk.Button(actions, text="●  Record with Noise Sample", command=self._record,
                                       relief="flat", bd=0, bg=ACCENT, fg="#08211e",
                                       activebackground="#88f5d8", font=("Segoe UI", 10, "bold"),
                                       padx=15, pady=10, cursor="hand2")
        self.record_button.pack(side="left")

        self.status = tk.Label(content, text="●  Ready  ·  Import a ringtone to build your local reference library.",
                               bg="#102a2a", fg=ACCENT, anchor="w", padx=14, pady=9,
                               font=("Segoe UI", 9))
        self.status.pack(fill="x", pady=(0, 13))
        self._refresh_devices()

        capture_tools = tk.Frame(content, bg=PANEL, padx=12, pady=10)
        capture_tools.pack(fill="x", pady=(0, 13))
        tk.Label(capture_tools, text="ANALYZE A CAPTURE", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(side="left", padx=(0, 12))
        self.recording_combo = ttk.Combobox(capture_tools, width=40, state="readonly")
        self.recording_combo.pack(side="left", padx=(0, 8), ipady=5)
        self.saved_analysis_button = tk.Button(capture_tools, text="Analyze saved recording",
                  command=self._analyze_saved_recording, relief="flat", bg=PANEL_2, fg=TEXT,
                  activebackground="#263955", font=("Segoe UI", 9, "bold"), padx=12,
                  pady=7, cursor="hand2")
        self.saved_analysis_button.pack(side="left", padx=(0, 8))
        self.upload_analysis_button = tk.Button(capture_tools, text="Upload audio…",
                  command=self._analyze_audio_file, relief="flat", bg="#173a3a", fg=ACCENT,
                  activebackground="#24514f", font=("Segoe UI", 9, "bold"), padx=12,
                  pady=7, cursor="hand2")
        self.upload_analysis_button.pack(side="left")
        self.recording_paths: list[Path] = []
        self._refresh_recordings()

        cards = tk.Frame(content, bg=BG)
        cards.pack(fill="x", pady=(0, 14))
        self.metric_labels: dict[str, tk.Label] = {}
        for title, value, color in (("BEST CANDIDATE", "—", ACCENT), ("MATCH SCORE", "—", BLUE),
                                     ("PEAK PAIRS", "—", ORANGE), ("MATCH OFFSET", "—", ACCENT)):
            card = tk.Frame(cards, bg=PANEL, padx=16, pady=12)
            card.pack(side="left", fill="x", expand=True, padx=(0, 10))
            tk.Label(card, text=title, bg=PANEL, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w")
            label = tk.Label(card, text=value, bg=PANEL, fg=color, font=("Segoe UI", 16, "bold"))
            label.pack(anchor="w", pady=(7, 0))
            self.metric_labels[title] = label

        visualizers = tk.Frame(content, bg=BG)
        visualizers.pack(fill="both", expand=True)
        visualizers.grid_columnconfigure(0, weight=1, uniform="v")
        visualizers.grid_columnconfigure(1, weight=1, uniform="v")
        visualizers.grid_rowconfigure(0, weight=1)
        self.live_panel, self.live_wave, self.live_spec, self.live_selection_label = self._visualizer(
            visualizers, 0, "LIVE INPUT", "Microphone recording", ACCENT)
        self.ref_panel, self.ref_wave, self.ref_spec, self.reference_selection_label = self._visualizer(
            visualizers, 1, "MATCHED REFERENCE", "Top candidate from imported library", BLUE)
        self.live_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.ref_panel.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        self._build_constellation_legend(content)

        footer = tk.Frame(content, bg=BG)
        footer.pack(fill="x", pady=(13, 0))
        self.library_label = tk.Label(footer, text="REFERENCE LIBRARY  ·  0 tracks", bg=BG,
                                      fg=MUTED, font=("Segoe UI", 8, "bold"))
        self.library_label.pack(side="left")
        tk.Button(footer, text="＋  Import audio", command=self._import_audio, relief="flat",
                  bg=PANEL_2, fg=TEXT, activebackground="#263955", font=("Segoe UI", 9, "bold"),
                  padx=14, pady=8, cursor="hand2").pack(side="right")

        self.analysis = tk.Frame(content, bg=BG)
        self.analysis.pack(fill="x", pady=(12, 0))
        self._build_analysis()
        self.performance_panel = tk.Frame(content, bg=PANEL, padx=18, pady=16)
        self.performance_panel.pack(fill="x", pady=(14, 12))
        self._build_performance()

    def _scroll_page(self, event: Any) -> None:
        if getattr(event, "delta", 0):
            self.page_scroll.yview_scroll(int(-event.delta / 120), "units")

    def _scroll_to(self, target: tk.Widget) -> None:
        self.root.update_idletasks()
        content_height = max(1, self.page_content.winfo_height())
        self.page_scroll.yview_moveto(target.winfo_y() / content_height)

    def _visualizer(self, parent: tk.Misc, column: int, title: str,
                    subtitle: str, accent: str) -> tuple[tk.Frame, tk.Canvas, tk.Canvas, tk.Label]:
        panel = tk.Frame(parent, bg=PANEL, padx=15, pady=13)
        header = tk.Frame(panel, bg=PANEL)
        header.pack(fill="x", pady=(0, 10))
        tk.Label(header, text=title, bg=PANEL, fg=accent,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w")
        tk.Label(header, text=subtitle, bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(3, 0))
        wave = tk.Canvas(panel, height=130, bg="#081321", highlightthickness=0)
        wave.pack(fill="x", pady=(0, 8))
        key = "live" if column == 0 else "reference"
        wave.bind("<ButtonPress-1>", lambda event, k=key: self._begin_selection(event, k))
        wave.bind("<B1-Motion>", lambda event, k=key: self._drag_selection(event, k))
        wave.bind("<ButtonRelease-1>", lambda event, k=key: self._end_selection(event, k))
        controls = tk.Frame(panel, bg=PANEL)
        controls.pack(fill="x", pady=(0, 10))
        tk.Button(controls, text="▶  Play selection", command=lambda k=key: self._play_selection(k),
                  relief="flat", bg="#173a3a", fg=ACCENT, activebackground="#24514f",
                  font=("Segoe UI", 8, "bold"), padx=10, pady=6, cursor="hand2").pack(side="left")
        tk.Button(controls, text="■  Stop", command=self._stop_playback,
                  relief="flat", bg=PANEL_2, fg=TEXT, activebackground="#263955",
                  font=("Segoe UI", 8, "bold"), padx=10, pady=6, cursor="hand2").pack(side="left", padx=6)
        tk.Button(controls, text="⌕  Identify selection", command=lambda k=key: self._identify_selection(k),
                  relief="flat", bg="#1d2b45", fg=BLUE, activebackground="#2a3d5d",
                  font=("Segoe UI", 8, "bold"), padx=10, pady=6,
                  cursor="hand2").pack(side="left")
        selection_label = tk.Label(controls, text="Drag across waveform to select audio",
                                   bg=PANEL, fg=MUTED, font=("Segoe UI", 8))
        selection_label.pack(side="left", padx=6)
        tk.Label(panel, text="FREQUENCY  ×  TIME   ·   PEAK CONSTELLATION",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 7, "bold")).pack(anchor="w", pady=(0, 5))
        spec = tk.Canvas(panel, height=380, bg="#081321", highlightthickness=0)
        spec.pack(fill="both", expand=True)
        spec.bind("<MouseWheel>", lambda event, c=column: self._zoom_spec(event, c))
        spec.bind("<Button-4>", lambda event, c=column: self._zoom_spec(event, c, 1))
        spec.bind("<Button-5>", lambda event, c=column: self._zoom_spec(event, c, -1))
        return panel, wave, spec, selection_label

    def _build_constellation_legend(self, parent: tk.Misc) -> None:
        legend = tk.Frame(parent, bg=PANEL, padx=12, pady=7)
        legend.pack(fill="x", pady=(6, 0))
        tk.Label(legend, text="PEAK CONSTELLATION", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(side="left", padx=(0, 15))
        for text, color in (("●  Live peaks", ACCENT), ("●  Reference peaks", BLUE),
                            ("━  Matching anchor → target pair", MATCH_COLOR)):
            tk.Label(legend, text=text, bg=PANEL, fg=color,
                     font=("Segoe UI", 8, "bold")).pack(side="left", padx=(0, 16))
        tk.Label(legend, text="Gold lines mark peak pairs found in both tracks",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 8)).pack(side="right")

    def _begin_selection(self, event: Any, key: str) -> None:
        canvas = self.live_wave if key == "live" else self.ref_wave
        fraction = float(np.clip(event.x / max(1, canvas.winfo_width()), 0, 1))
        self.selection_drag = (key, fraction)
        self.audio_selection[key] = (fraction, fraction)
        self.selection_active[key] = True
        self._update_selection_display(key)

    def _drag_selection(self, event: Any, key: str) -> None:
        if not self.selection_drag or self.selection_drag[0] != key:
            return
        canvas = self.live_wave if key == "live" else self.ref_wave
        start = self.selection_drag[1]
        end = float(np.clip(event.x / max(1, canvas.winfo_width()), 0, 1))
        self.audio_selection[key] = (min(start, end), max(start, end))
        self._update_selection_display(key)

    def _end_selection(self, event: Any, key: str) -> None:
        self._drag_selection(event, key)
        self.selection_drag = None
        canvas = self.live_wave if key == "live" else self.ref_wave
        samples = self.live_samples if key == "live" else self.reference_samples
        self._draw_wave(canvas, samples, ACCENT if key == "live" else BLUE)

    def _update_selection_display(self, key: str) -> None:
        samples = self.live_samples if key == "live" else self.reference_samples
        label = self.live_selection_label if key == "live" else self.reference_selection_label
        start, end = self.audio_selection[key]
        duration = len(samples) / SAMPLE_RATE
        if self.selection_active[key]:
            label.configure(text=f"Selected  {start * duration:.1f}s – {end * duration:.1f}s  ·  drag waveform")
        else:
            label.configure(text=f"Full clip  ·  {duration:.1f}s  ·  drag waveform to select a section")
        canvas = self.live_wave if key == "live" else self.ref_wave
        self._draw_wave(canvas, samples, ACCENT if key == "live" else BLUE)

    def _play_selection(self, key: str) -> None:
        samples = self.live_samples if key == "live" else self.reference_samples
        if not len(samples):
            self.status.configure(text="●  No audio is loaded in this player yet.", fg=ORANGE, bg="#30251a")
            return
        start, end = self.audio_selection[key]
        first = int(start * len(samples))
        last = int(end * len(samples))
        if last - first < int(0.08 * SAMPLE_RATE):
            first, last = 0, len(samples)
            self.audio_selection[key] = (0.0, 1.0)
            self.selection_active[key] = False
            self._update_selection_display(key)
        try:
            sd.stop()
            sd.play(np.asarray(samples[first:last], dtype=np.float32), samplerate=SAMPLE_RATE, blocking=False)
            duration = (last - first) / SAMPLE_RATE
            self.status.configure(text=f"▶  Playing {key} audio selection  ·  {duration:.1f}s  ·  click Stop to end",
                                  fg=ACCENT, bg="#102a2a")
        except Exception as error:
            self.status.configure(text=f"●  Audio playback unavailable: {error}", fg=ORANGE, bg="#30251a")

    def _stop_playback(self) -> None:
        try:
            sd.stop()
            self.status.configure(text="■  Playback stopped.", fg=TEXT, bg="#17243a")
        except Exception as error:
            self.status.configure(text=f"●  Could not stop playback: {error}", fg=ORANGE, bg="#30251a")

    def _identify_selection(self, key: str) -> None:
        samples = self.live_samples if key == "live" else self.reference_samples
        if not len(samples):
            self.status.configure(text="●  No audio is loaded in this visualizer yet.", fg=ORANGE, bg="#30251a")
            return
        start, end = self.audio_selection[key] if self.selection_active[key] else (0.0, 1.0)
        first, last = int(start * len(samples)), int(end * len(samples))
        selected = np.asarray(samples[first:last], dtype=np.float32)
        if selected.size < int(0.5 * SAMPLE_RATE):
            self.status.configure(text="●  Select at least half a second of audio to identify it.",
                                  fg=ORANGE, bg="#30251a")
            return
        if self.busy:
            return
        self._set_busy(True)
        self.status.configure(text=f"⌕  Matching selected section  ·  {len(selected) / SAMPLE_RATE:.1f}s…",
                              fg=BLUE, bg="#17243a")
        threading.Thread(target=self._samples_analysis_worker,
                         args=(selected, f"selected {key} segment"), daemon=True).start()

    def _samples_analysis_worker(self, samples: np.ndarray, source: str) -> None:
        try:
            self._process_query(samples, source=source)
        except Exception as error:
            self.root.after(0, lambda exc=error: self._finish_error(exc))

    def _zoom_spec(self, event: Any, column: int, direction: int | None = None) -> str:
        key = "live" if column == 0 else "reference"
        delta = direction if direction is not None else (1 if event.delta > 0 else -1)
        self.spectrogram_zoom[key] = float(np.clip(self.spectrogram_zoom[key] * (1.25 if delta > 0 else 0.8), 1, 8))
        feature = self.live_features if key == "live" else self.reference_features
        canvas = self.live_spec if key == "live" else self.ref_spec
        if feature:
            self._draw_spec(canvas, feature, ACCENT if key == "live" else BLUE)
        return "break"

    def _build_analysis(self):
        head = tk.Frame(self.analysis, bg=BG)
        head.pack(fill="x")
        tk.Label(head, text="SIGNAL ANALYSIS", bg=BG, fg=ACCENT,
                 font=("Segoe UI", 9, "bold")).pack(side="left")
        self.analysis_hint = tk.Label(head, text="Five-second confidence windows · select a recording to populate",
                                      bg=BG, fg=MUTED, font=("Segoe UI", 8))
        self.analysis_hint.pack(side="right")
        tk.Label(self.analysis, text="ALIGNED SIGNAL COMPARISON · NORMALIZED AMPLITUDE vs TIME",
                 bg=BG, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(10, 0))
        self.comparison_graph = tk.Canvas(self.analysis, height=180, bg=PANEL,
                                          highlightthickness=0)
        self.comparison_graph.pack(fill="x", pady=(7, 2))
        self.comparison_graph.bind("<Configure>", lambda _event: self._draw_signal_comparison())
        comparison_legend = tk.Frame(self.analysis, bg=BG)
        comparison_legend.pack(fill="x", pady=(0, 8))
        for label, color in (("━  Live recording", ACCENT),
                             ("━  Matched reference, shifted by match offset", BLUE),
                             ("│  Aligned fingerprint peaks", MATCH_COLOR)):
            tk.Label(comparison_legend, text=label, bg=BG, fg=color,
                     font=("Segoe UI", 8)).pack(side="left", padx=(4, 14))
        tk.Label(self.analysis, text="MATCH CONFIDENCE · 5-SECOND WINDOWS",
                 bg=BG, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(2, 0))
        self.analysis_graph = tk.Canvas(self.analysis, height=230, bg=PANEL,
                                       highlightthickness=0)
        self.analysis_graph.pack(fill="x", pady=(9, 5))
        self.analysis_graph.bind("<Configure>", lambda _event: self._draw_analysis_graph())
        legend = tk.Frame(self.analysis, bg=BG)
        legend.pack(fill="x", pady=(1, 6))
        tk.Label(legend, text="●  Match score in each 5-second window", bg=BG, fg=ACCENT,
                 font=("Segoe UI", 8)).pack(side="left", padx=(4, 14))
        tk.Label(legend, text="●  Score is measured against the selected reference", bg=BG, fg=BLUE,
                 font=("Segoe UI", 8)).pack(side="left")
        tk.Label(self.analysis, text="3-SECOND SEGMENT COVERAGE", bg=BG, fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(5, 0))
        self.segment_canvas = tk.Canvas(self.analysis, height=66, bg=BG, highlightthickness=0)
        self.segment_canvas.pack(fill="x", pady=(7, 0))

    def _build_performance(self) -> None:
        tk.Label(self.performance_panel, text="PERFORMANCE OVER TIME", bg=PANEL, fg=BLUE,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w")
        tk.Label(self.performance_panel, text="Recognition score and time required to analyze each capture",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", pady=(3, 8))
        charts = tk.Frame(self.performance_panel, bg=PANEL)
        charts.pack(fill="x")
        charts.grid_columnconfigure(0, weight=1, uniform="chart")
        charts.grid_columnconfigure(1, weight=1, uniform="chart")
        left = tk.Frame(charts, bg="#0b1424", padx=10, pady=8)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        right = tk.Frame(charts, bg="#0b1424", padx=10, pady=8)
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        tk.Label(left, text="MATCH SCORE · %", bg="#0b1424", fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w")
        tk.Label(right, text="CAPTURE LENGTH vs ANALYSIS TIME", bg="#0b1424", fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w")
        self.score_graph = tk.Canvas(left, height=190, bg="#0b1424", highlightthickness=0)
        self.score_graph.pack(fill="both", expand=True)
        self.score_graph.bind("<Configure>", lambda _event: self._draw_performance_graphs())
        self.speed_graph = tk.Canvas(right, height=190, bg="#0b1424", highlightthickness=0)
        self.speed_graph.pack(fill="both", expand=True)
        self.speed_graph.bind("<Configure>", lambda _event: self._draw_performance_graphs())
        legend = tk.Frame(self.performance_panel, bg=PANEL)
        legend.pack(fill="x", pady=(9, 0))
        tk.Label(legend, text="●  Score by recognition attempt", bg=PANEL, fg=BLUE,
                 font=("Segoe UI", 8)).pack(side="left", padx=(3, 14))
        tk.Label(legend, text="●  Each point: capture duration (x) and analysis time (y)",
                 bg=PANEL, fg=ACCENT, font=("Segoe UI", 8)).pack(side="left")

    def _navigate(self, name: str) -> None:
        self.current_view = name
        for nav, button in self.nav_buttons.items():
            button.configure(bg=PANEL_2 if nav == name else "#0e1728",
                             fg=ACCENT if nav == name else MUTED)
        titles = {"Overview": "Live identification", "Analysis": "Signal analysis",
                  "Performance": "Recognition performance"}
        self.page_title.configure(text=titles[name])
        if name == "Analysis":
            self.analysis_hint.configure(text="Confidence is calculated for each five-second prefix of the recording")
            self.root.after_idle(lambda: self._scroll_to(self.analysis))
        elif name == "Performance":
            self.root.after_idle(lambda: self._scroll_to(self.performance_panel))
        else:
            self.root.after_idle(lambda: self.page_scroll.yview_moveto(0))
        if self.live_features:
            self._draw_segments(self.live_features, self.last_results)
            self._draw_signal_comparison()
            self._draw_analysis_graph()
        self._draw_performance_graphs()

    def _refresh_devices(self):
        try:
            previous_device = None
            if getattr(self, "devices", None) and self.input_combo.current() >= 0:
                previous_device = self.devices[self.input_combo.current()][0]
            default_input = sd.default.device[0]
            raw_devices = sd.query_devices()
            devices = []
            for i, device_info in enumerate(raw_devices):
                channels = int(device_info["max_input_channels"])
                if channels <= 0:
                    continue
                host_api = sd.query_hostapis(int(device_info["hostapi"]))["name"]
                is_default = i == default_input
                label = f"{device_info['name']} ({host_api})"
                if is_default:
                    label += " · Windows default"
                devices.append((i, label, float(device_info["default_samplerate"]), channels))
            self.devices = devices
            self.input_combo["values"] = [item[1] for item in devices]
            if devices:
                selected = next((i for i, item in enumerate(devices)
                                 if item[0] == previous_device), None)
                if selected is None:
                    selected = next((i for i, item in enumerate(devices)
                                     if item[0] == default_input), 0)
                self.input_combo.current(selected)
            else:
                self.input_combo.set("No microphone found")
        except Exception as error:
            self.input_combo.set("Audio input unavailable")
            self.status.configure(text=f"●  Microphone unavailable: {error}", fg=ORANGE, bg="#30251a")

    def _record(self):
        if self.busy:
            return
        if not getattr(self, "devices", []):
            messagebox.showerror(APP_NAME, "Connect or select an available microphone first.")
            return
        selection = self.input_combo.current()
        if selection < 0 or selection >= len(self.devices):
            messagebox.showerror(APP_NAME, "Choose an input device from the microphone list first.")
            return
        device, label, default_rate, channels = self.devices[selection]
        self.busy = True
        self.record_button.configure(state="disabled", text="●  Recording…")
        self.status.configure(
            text=(f"●  Stay quiet for {NOISE_SECONDS:g}s; start the ringtone when prompted. "
                  f"The app then captures {RECORD_SECONDS}s through {label}."),
                              fg=ORANGE, bg="#30251a")
        threading.Thread(target=self._record_worker,
                         args=(device, label, default_rate, channels), daemon=True).start()

    def _refresh_recordings(self) -> None:
        self.recording_paths = sorted(
            (path for path in RECORDINGS_DIR.glob("*.wav")
             if not path.stem.endswith("_noise")),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        self.recording_combo["values"] = [
            f"{path.name}  ·  {path.stat().st_size / 1024:.0f} KB" for path in self.recording_paths
        ]
        if self.recording_paths:
            self.recording_combo.current(0)
        else:
            self.recording_combo.set("No saved microphone recordings yet")

    def _analyze_saved_recording(self) -> None:
        index = self.recording_combo.current()
        if index < 0 or index >= len(self.recording_paths):
            messagebox.showinfo(APP_NAME, "There are no saved microphone recordings to analyze yet.")
            return
        self._start_file_analysis(self.recording_paths[index])

    def _analyze_audio_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose a recording to analyze",
            filetypes=[("Audio files", "*.wav *.flac *.ogg *.aiff *.aif *.mp3"),
                       ("All files", "*.*")],
        )
        if path:
            self._start_file_analysis(Path(path))

    def _start_file_analysis(self, path: Path) -> None:
        if self.busy:
            return
        self._set_busy(True)
        self.status.configure(text=f"●  Analyzing {path.name} against the ringtone library…",
                              fg=BLUE, bg="#17243a")
        threading.Thread(target=self._file_analysis_worker, args=(path,), daemon=True).start()

    def _file_analysis_worker(self, path: Path) -> None:
        try:
            samples, _ = load_audio(path)
            noise_path = path.with_name(f"{path.stem}_noise.wav")
            noise_profile = load_audio(noise_path)[0] if noise_path.is_file() else None
            self._process_query(samples, source=path.name, noise_profile=noise_profile)
        except Exception as error:
            self.root.after(0, lambda exc=error: self._finish_error(exc))

    def _record_worker(self, device: int, label: str, default_rate: float,
                       max_channels: int) -> None:
        try:
            capture_rate = None
            capture_channels = None
            rates = list(dict.fromkeys((SAMPLE_RATE, int(round(default_rate)), 48_000, 44_100)))
            channel_options = list(dict.fromkeys((1, min(2, max_channels))))
            failures = []
            for rate in rates:
                if rate <= 0:
                    continue
                for channels in channel_options:
                    try:
                        sd.check_input_settings(device=device, channels=channels,
                                                dtype="float32", samplerate=rate)
                        capture_rate, capture_channels = rate, channels
                        break
                    except Exception as error:
                        failures.append(str(error))
                if capture_rate is not None:
                    break
            if capture_rate is None or capture_channels is None:
                detail = failures[-1] if failures else "No compatible sample rate was found."
                raise RuntimeError(f"Cannot record from {label}. Check Windows microphone access. {detail}")

            noise_frame_count = int(round(NOISE_SECONDS * capture_rate))
            query_frame_count = int(round(RECORD_SECONDS * capture_rate))
            capture = sd.rec(noise_frame_count + query_frame_count, samplerate=capture_rate,
                             channels=capture_channels, dtype="float32", device=device)
            time.sleep(NOISE_SECONDS)
            self.root.after(0, lambda: self.status.configure(
                text="●  Noise sample ready. Start playing the ringtone now…",
                fg=ACCENT, bg="#102a2a"))
            sd.wait()
            noise_profile = prepare_audio(capture[:noise_frame_count].copy(), capture_rate)
            samples = prepare_audio(capture[noise_frame_count:].copy(), capture_rate)
            peak_level = float(np.max(np.abs(samples))) if samples.size else 0.0
            rms_level = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
            if peak_level <= 1e-6:
                raise RuntimeError(
                    f"{label} recorded silence. Select the headset microphone (not its headphone/output device), "
                    "check Windows microphone privacy access, then try again."
                )
            path = RECORDINGS_DIR / f"capture_{int(time.time())}.wav"
            noise_path = path.with_name(f"{path.stem}_noise.wav")
            sf.write(path, samples, SAMPLE_RATE)
            sf.write(noise_path, noise_profile, SAMPLE_RATE)
            level_note = "low input level; move the headset mic closer" if rms_level < 0.001 else "mic level OK"
            self._process_query(samples, f"{path.name} · {label} · {level_note}", noise_profile)
        except Exception as error:
            self.root.after(0, lambda exc=error: self._finish_error(exc))

    def _process_query(self, samples: np.ndarray, source: str = "recording",
                       noise_profile: np.ndarray | None = None) -> None:
        started = time.perf_counter()
        query = extract_fingerprint(samples, noise_profile, self._publish_analysis_stage)
        self._publish_analysis_stage("3/4  Reading imported ringtone fingerprints…")
        library = load_library()
        if not library:
            raise RuntimeError("No imported ringtone fingerprints are available. Import an MP3 or other audio file first.")
        self._publish_analysis_stage(
            f"4/4  Comparing the cleaned recording with {len(library)} imported ringtone(s)…"
        )
        results = match_fingerprints(query["hashes"], library)
        elapsed = time.perf_counter() - started
        winner = accepted_match(results)
        display_candidate = winner or (results[0] if results else None)
        reference_samples = np.array([], dtype=np.float32)
        reference_features = None
        if display_candidate:
            self._publish_analysis_stage(
                f"Loading {display_candidate['name']} from the imported library for comparison…"
            )
            # Show the closest reference for comparison even when it is not an
            # accepted identification.
            entry = library[display_candidate["name"]]
            try:
                reference_path = (self.root_path / entry["file"]).resolve()
                reference_samples, _ = load_audio(reference_path)
                reference_features = extract_fingerprint(reference_samples)
            except (OSError, ValueError, KeyError):
                pass
        self.root.after(0, lambda: self._show_result(samples, query, results, winner,
                                                      reference_samples, reference_features, elapsed, source))

    def _publish_analysis_stage(self, text: str) -> None:
        """Show worker progress in the Tk window before continuing the analysis."""
        updated = threading.Event()

        def update_status() -> None:
            self.status.configure(text=f"●  {text}", fg=BLUE, bg="#17243a")
            updated.set()

        self.root.after(0, update_status)
        if updated.wait(timeout=2):
            # Let Tk repaint so short analysis steps remain visible to the user.
            time.sleep(0.25)

    @property
    def root_path(self) -> Path:
        from .config import BASE_DIR
        return BASE_DIR

    def _show_result(self, samples: np.ndarray, query: AudioFeatures,
                     results: list[MatchResult], winner: MatchResult | None,
                     ref_samples: np.ndarray, ref_features: AudioFeatures | None,
                     elapsed: float, source: str) -> None:
        self.live_samples, self.live_features = samples, query
        self.reference_samples, self.reference_features = ref_samples, ref_features
        self.audio_selection = {"live": (0.0, 1.0), "reference": (0.0, 1.0)}
        self.selection_active = {"live": False, "reference": False}
        self._update_selection_display("live")
        self._update_selection_display("reference")
        self.last_result = winner
        self.last_results = results
        self.matched_constellation_pairs = self._find_matched_constellation_pairs()
        self.last_match_seconds = elapsed
        self._refresh_recordings()
        self.performance_history.append({"duration": query["duration"],
                                         "match_seconds": elapsed,
                                         "score": results[0]["score"] if results else 0.0})
        self.performance_history = self.performance_history[-12:]
        self._draw_performance_graphs()
        best = results[0] if results else None
        # The matcher ranks every library track, but any positive aligned match
        # is now reported as an identification.
        candidate_name = winner["name"] if winner else "No ringtone identified"
        self.metric_labels["BEST CANDIDATE"].configure(text=candidate_name)
        self.metric_labels["MATCH SCORE"].configure(text=self._format_match_score(best["score"]) if best else "0.0%")
        self.metric_labels["PEAK PAIRS"].configure(text=f"{best['matches']:,}" if best else "0")
        self.metric_labels["MATCH OFFSET"].configure(text=f"{max(0, best['offset']) * 512 / SAMPLE_RATE:.1f}s" if best else "—")
        if winner:
            self.status.configure(text=f"●  Match found: {winner['name']}  ·  {elapsed * 1000:.0f} ms analysis  ·  {source}",
                                  fg=ACCENT, bg="#102a2a")
        else:
            self.status.configure(text=f"●  No ringtone identified. No matching fingerprint found in the imported library for {source}.",
                                  fg=ORANGE, bg="#30251a")
        self._draw_wave(self.live_wave, self.live_samples, ACCENT)
        self._draw_spec(self.live_spec, self.live_features, ACCENT)
        if self.reference_features is not None:
            self._draw_wave(self.ref_wave, self.reference_samples, BLUE)
            self._draw_spec(self.ref_spec, self.reference_features, BLUE)
        self._draw_segments(query, results)
        self._draw_signal_comparison()
        self._draw_analysis_graph()
        self._set_busy(False)

    @staticmethod
    def _format_match_score(score: float) -> str:
        percent = score * 100
        if 0 < percent < 0.1:
            return "<0.1%"
        return f"{percent:.1f}%"

    def _find_matched_constellation_pairs(self) -> list[tuple[int, int, int, int, int, int, int, int]]:
        """Return aligned anchor/target peaks for drawing on both spectrograms."""
        if not self.last_result or not self.live_features or not self.reference_features:
            return []
        entry = self.library.get(self.last_result["name"])
        if not entry:
            return []
        index = entry.get("index", {})
        offset = self.last_result["offset"]
        pairs: set[tuple[int, int, int, int, int, int, int, int]] = set()
        for hash_key, live_anchor in self.live_features["hashes"]:
            try:
                anchor_bin, target_bin, delta = (int(part) for part in hash_key.split(":"))
            except ValueError:
                continue
            closest = None
            for anchor_shift in (-2, -1, 0, 1, 2):
                for target_shift in (-2, -1, 0, 1, 2):
                    for delay_shift in (-1, 0, 1):
                        reference_key = (f"{anchor_bin + anchor_shift}:"
                                         f"{target_bin + target_shift}:"
                                         f"{delta + delay_shift}")
                        for reference_anchor in index.get(reference_key, []):
                            distance = abs((reference_anchor - live_anchor) - offset)
                            if distance <= 1 and (closest is None or distance < closest[0]):
                                try:
                                    ref_anchor_bin, ref_target_bin, ref_delta = (
                                        int(part) for part in reference_key.split(":")
                                    )
                                except ValueError:
                                    continue
                                closest = (distance, reference_anchor, ref_anchor_bin,
                                           ref_target_bin, ref_delta)
            if closest:
                _, reference_anchor, ref_anchor_bin, ref_target_bin, ref_delta = closest
                pairs.add((live_anchor, anchor_bin, live_anchor + delta, target_bin,
                           reference_anchor, ref_anchor_bin,
                           reference_anchor + ref_delta, ref_target_bin))
        ordered = sorted(pairs)
        # Keep the overlay readable on dense fingerprints while sampling evenly.
        limit = 160
        step = max(1, int(np.ceil(len(ordered) / limit)))
        return ordered[::step][:limit]

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.record_button.configure(state="disabled" if busy else "normal",
                                     text="●  Recording + calibrating…" if busy
                                     else "●  Record with Noise Sample")
        self.saved_analysis_button.configure(state="disabled" if busy else "normal")
        self.upload_analysis_button.configure(state="disabled" if busy else "normal")
        self.recording_combo.configure(state="disabled" if busy else "readonly")

    def _finish_error(self, error: Exception) -> None:
        self._set_busy(False)
        self.status.configure(text=f"●  Audio processing error: {error}", fg=ORANGE, bg="#30251a")

    def _draw_wave(self, canvas: tk.Canvas, samples: np.ndarray, color: str) -> None:
        canvas.delete("all")
        width, height = max(10, canvas.winfo_width()), max(10, canvas.winfo_height())
        for tick in range(5):
            x = width * tick / 4
            canvas.create_line(x, 0, x, height - 16, fill="#16243a")
            canvas.create_text(x + (3 if tick == 0 else -3), height - 8,
                               text=f"{tick * (len(samples) / SAMPLE_RATE) / 4:.1f}s",
                               anchor="w" if tick == 0 else "e", fill=MUTED,
                               font=("Segoe UI", 7))
        canvas.create_line(0, height / 2, width, height / 2, fill="#26354b")
        if samples is None or not len(samples):
            canvas.create_text(width / 2, height / 2, text="Waiting for audio", fill=MUTED,
                               font=("Segoe UI", 9))
            return
        key = "live" if canvas is self.live_wave else "reference"
        selection_start, selection_end = self.audio_selection[key]
        if self.selection_active[key] and selection_end > selection_start:
            selection_color = ACCENT if key == "live" else BLUE
            canvas.create_rectangle(selection_start * width, 2, selection_end * width, height - 16,
                                    fill="#183d4b", stipple="gray50", outline=selection_color,
                                    tags="selection-range")
        buckets = max(1, width // 2)
        step = max(1, len(samples) // buckets)
        center = height / 2
        amplitude = max(float(np.percentile(np.abs(samples), 99.5)), 1e-7)
        scale = (height - 24) * 0.44 / amplitude
        for x in range(min(buckets, (len(samples) + step - 1) // step)):
            part = samples[x * step:min(len(samples), (x + 1) * step)]
            if part.size:
                canvas.create_line(x * 2, center - float(part.max()) * scale,
                                   x * 2, center - float(part.min()) * scale, fill=color)

    def _draw_spec(self, canvas: tk.Canvas, feature: AudioFeatures | None, accent: str) -> None:
        canvas.delete("all")
        width, height = max(40, canvas.winfo_width()), max(40, canvas.winfo_height())
        for i in range(1, 5):
            y = height * i / 5
            canvas.create_line(0, y, width, y, fill="#17243a")
            hz = int((1 - i / 5) * 5000)
            canvas.create_text(5, y - 7, anchor="w", text=f"{hz} Hz", fill="#64758f",
                               font=("Segoe UI", 7))
        if not feature or not feature["magnitude"].size:
            canvas.create_text(width / 2, height / 2, text="Spectrogram appears after a recording",
                               fill=MUTED, font=("Segoe UI", 9))
            return
        mag, freqs = feature["magnitude"], feature["frequencies"]
        max_hz = 5000
        bins = np.flatnonzero(freqs <= max_hz)
        if bins.size < 2:
            return
        zoom = self.spectrogram_zoom["live" if canvas is self.live_spec else "reference"]
        span = max(1, int(mag.shape[1] / zoom))
        start = max(0, (mag.shape[1] - span) // 2)
        end = start + span
        reduced = mag[bins, start:end]
        reduced = np.log1p(reduced)
        low, high = np.percentile(reduced, (38, 99.6))
        scaled = np.clip((reduced - low) / max(high - low, 1e-9), 0, 1)
        # Draw compact time-frequency cells; time stays on x and frequency on y.
        columns = min(scaled.shape[1], max(1, width // 3))
        edges = np.linspace(0, scaled.shape[1], columns + 1).astype(int)
        rows = min(160, len(bins))
        y_edges = np.linspace(0, len(bins), rows + 1).astype(int)
        palette = [(12, 25, 44), (24, 67, 93), (39, 140, 143), (84, 216, 173), (237, 226, 158)]
        def color_at(value: float) -> str:
            position = value * (len(palette) - 1)
            lower = int(position)
            upper = min(len(palette) - 1, lower + 1)
            blend = position - lower
            rgb = tuple(int(palette[lower][i] * (1 - blend) + palette[upper][i] * blend) for i in range(3))
            return "#%02x%02x%02x" % rgb
        for col in range(columns):
            chunk = scaled[:, edges[col]:max(edges[col] + 1, edges[col + 1])]
            col_values = np.max(chunk, axis=1)
            for row in range(rows):
                value = float(np.max(col_values[y_edges[row]:max(y_edges[row] + 1, y_edges[row + 1])]))
                x0, x1 = col * width / columns, (col + 1) * width / columns + 1
                y0, y1 = height - (row + 1) * height / rows, height - row * height / rows + 1
                canvas.create_rectangle(x0, y0, x1, y1, fill=color_at(value), outline="")
        for tick in range(5):
            x = width * tick / 4
            canvas.create_line(x, 0, x, height, fill="#1b2b40", stipple="gray50")
            time_value = (start + (end - start) * tick / 4) * 512 / SAMPLE_RATE
            canvas.create_text(x + (3 if tick == 0 else -3), height - 4,
                               text=f"{time_value:.1f}s",
                               anchor="w" if tick == 0 else "e",
                               fill="#c2ccda", font=("Segoe UI", 7))
        # Ordinary detected peaks form the constellation background.
        for frame, freq_bin in feature["peaks"]:
            hz = freqs[freq_bin]
            if hz <= max_hz and start <= frame < end:
                x = (frame - start) / max(1, end - start) * width
                y = height - hz / max_hz * height
                canvas.create_oval(x - 1, y - 1, x + 1.7, y + 1.7, fill=accent, outline="")

        is_live = canvas is self.live_spec
        for pair in self.matched_constellation_pairs:
            if is_live:
                points = ((pair[0], pair[1]), (pair[2], pair[3]))
            else:
                points = ((pair[4], pair[5]), (pair[6], pair[7]))
            coordinates = []
            for frame, freq_bin in points:
                if freq_bin < 0 or freq_bin >= len(freqs):
                    coordinates = []
                    break
                hz = freqs[freq_bin]
                if hz > max_hz or not start <= frame < end:
                    coordinates = []
                    break
                x = (frame - start) / max(1, end - start) * width
                y = height - hz / max_hz * height
                coordinates.extend((x, y))
            if coordinates:
                canvas.create_line(*coordinates, fill=MATCH_COLOR, width=1.6,
                                   stipple="gray50")
                for point in (coordinates[:2], coordinates[2:]):
                    x, y = point
                    canvas.create_oval(x - 3.2, y - 3.2, x + 3.2, y + 3.2,
                                       fill=MATCH_COLOR, outline="#081321", width=1)

    def _draw_signal_comparison(self) -> None:
        """Plot live and reference amplitude envelopes on the aligned time axis."""
        canvas = self.comparison_graph
        canvas.delete("all")
        width, height = max(100, canvas.winfo_width()), max(100, canvas.winfo_height())
        if not len(self.live_samples) or not len(self.reference_samples) or not self.last_result:
            canvas.create_text(width / 2, height / 2,
                               text="Identify a ringtone to compare the live signal with its reference",
                               fill=MUTED, font=("Segoe UI", 9))
            return

        left, right, top, bottom = 48, width - 18, 18, height - 30
        live_duration = len(self.live_samples) / SAMPLE_RATE
        reference_duration = len(self.reference_samples) / SAMPLE_RATE
        offset_seconds = self.last_result["offset"] * 512 / SAMPLE_RATE
        for mark in (0, 0.5, 1):
            y = bottom - mark * (bottom - top)
            canvas.create_line(left, y, right, y, fill="#26354b")
            canvas.create_text(left - 8, y, text=f"{mark:.1f}", anchor="e",
                               fill=MUTED, font=("Segoe UI", 7))
        duration = max(0.01, live_duration)
        for tick in range(5):
            x = left + (right - left) * tick / 4
            canvas.create_line(x, top, x, bottom, fill="#17243a")
            canvas.create_text(x, height - 13, text=f"{duration * tick / 4:.1f}s",
                               fill=MUTED, font=("Segoe UI", 7))

        count = max(80, min(600, right - left))

        def envelope(samples: np.ndarray, at_time: float) -> float:
            center = int(at_time * SAMPLE_RATE)
            radius = max(1, int(0.012 * SAMPLE_RATE))
            first, last = max(0, center - radius), min(len(samples), center + radius)
            if last <= first:
                return 0.0
            segment = samples[first:last]
            return float(np.sqrt(np.mean(np.square(segment))))

        live_values = [envelope(self.live_samples, duration * i / (count - 1))
                       for i in range(count)]
        ref_times = [duration * i / (count - 1) + offset_seconds for i in range(count)]
        reference_values = [envelope(self.reference_samples, t) if 0 <= t < reference_duration else None
                            for t in ref_times]
        live_scale = max(float(np.percentile(live_values, 95)), 1e-9)
        reference_valid = [value for value in reference_values if value is not None]
        ref_scale = max(float(np.percentile(reference_valid, 95)), 1e-9) if reference_valid else 1.0

        def draw_series(values: list[float | None], scale: float, color: str) -> None:
            previous = None
            for i, value in enumerate(values):
                if value is None:
                    previous = None
                    continue
                x = left + (right - left) * i / (count - 1)
                normalized = min(1.0, value / scale)
                y = bottom - normalized * (bottom - top)
                if previous:
                    canvas.create_line(previous[0], previous[1], x, y, fill=color, width=1.8,
                                       smooth=True)
                previous = (x, y)

        draw_series(live_values, live_scale, ACCENT)
        draw_series(reference_values, ref_scale, BLUE)
        live_anchor_frames = sorted({pair[0] for pair in self.matched_constellation_pairs})
        if live_anchor_frames:
            stride = max(1, int(np.ceil(len(live_anchor_frames) / 70)))
            for frame in live_anchor_frames[::stride]:
                t = frame * 512 / SAMPLE_RATE
                if 0 <= t <= duration:
                    x = left + (right - left) * t / duration
                    canvas.create_line(x, bottom - 3, x, bottom + 3,
                                       fill=MATCH_COLOR, width=1)
        canvas.create_text(right - 4, top + 4,
                           text=f"Reference shift: {offset_seconds:+.2f}s",
                           anchor="ne", fill=MUTED, font=("Segoe UI", 8))

    def _draw_segments(self, query: AudioFeatures, results: list[MatchResult]) -> None:
        canvas = self.segment_canvas
        canvas.delete("all")
        width = max(10, canvas.winfo_width())
        if not query["hashes"]:
            return
        candidate = results[0] if results else None
        candidate_name = self.last_result["name"] if self.last_result else (
            candidate["name"] if candidate else None
        )
        hashes = query["hashes"]
        duration = query["duration"]
        interval = 3
        pieces = max(1, int(np.ceil(duration / interval)))
        pad, gap = 4, 8
        cell_width = (width - 2 * pad - (pieces - 1) * gap) / pieces
        for i in range(pieces):
            left = pad + i * (cell_width + gap)
            start = i * interval
            end = min(duration, (i + 1) * interval)
            subset = [(key, frame) for key, frame in hashes
                      if start <= frame * 512 / SAMPLE_RATE < end]
            score = 0
            if candidate and subset:
                partial = match_fingerprints(subset, load_library())
                selected = next((item for item in partial if item["name"] == candidate_name), None)
                score = selected["score"] if selected else 0
            canvas.create_rectangle(left, 3, left + cell_width, 45, fill=PANEL, outline="#223047")
            canvas.create_text(left + 8, 14, anchor="w", text=f"{i * interval:02d}–{int(end):02d}s",
                               fill=MUTED, font=("Segoe UI", 7, "bold"))
            canvas.create_rectangle(left + 8, 24, left + cell_width - 8, 30, fill="#26354b", outline="")
            fill_width = max(0, cell_width - 16) * score
            if fill_width:
                canvas.create_rectangle(left + 8, 24, left + 8 + fill_width, 30,
                                        fill=ACCENT, outline="")
            canvas.create_text(left + cell_width - 8, 39, anchor="e", text=f"{score * 100:.0f}%",
                               fill=TEXT, font=("Segoe UI", 8, "bold"))

    def _draw_analysis_graph(self) -> None:
        canvas = self.analysis_graph
        canvas.delete("all")
        width, height = max(100, canvas.winfo_width()), max(100, canvas.winfo_height())
        features = self.live_features
        if not features or not features["hashes"]:
            canvas.create_text(width / 2, height / 2,
                               text="Record a ringtone to view confidence across time windows",
                               fill=MUTED, font=("Segoe UI", 10))
            return
        duration = features["duration"]
        windows = max(1, int(np.ceil(duration / 5)))
        library = load_library()
        best_name = self.last_result["name"] if self.last_result else None
        values: list[float] = []
        for window in range(windows):
            start_time = window * 5
            end_time = min(duration, (window + 1) * 5)
            window_hashes = [(key, frame) for key, frame in features["hashes"]
                             if start_time <= frame * 512 / SAMPLE_RATE < end_time]
            partial = match_fingerprints(window_hashes, library)
            selected = next((item for item in partial if item["name"] == best_name),
                            partial[0] if partial else None)
            values.append(selected["score"] if selected else 0.0)
        left, right, top, bottom = 48, width - 18, 18, height - 30
        for mark in (0, 0.5, 1):
            y = bottom - mark * (bottom - top)
            canvas.create_line(left, y, right, y, fill="#26354b")
            canvas.create_text(left - 8, y, text=f"{mark * 100:.0f}%", anchor="e",
                               fill=MUTED, font=("Segoe UI", 8))
        slot = (right - left) / windows
        for i, value in enumerate(values):
            bar_width = min(54, slot * 0.46)
            center = left + slot * (i + 0.5)
            bar_top = bottom - value * (bottom - top)
            color = ACCENT if value > 0 else "#44536a"
            canvas.create_rectangle(center - bar_width / 2, bar_top,
                                    center + bar_width / 2, bottom, fill=color, outline="")
            canvas.create_text(center, bottom + 12, text=f"{i * 5}–{min(duration, (i + 1) * 5):g}s",
                               fill=MUTED, font=("Segoe UI", 8))
            canvas.create_text(center, max(top + 8, bar_top - 10), text=f"{value * 100:.0f}%",
                               fill=TEXT, font=("Segoe UI", 8, "bold"))
        candidate = best_name or "No accepted match"
        canvas.create_text(left, 7, anchor="nw", text=f"Candidate: {candidate}",
                           fill=BLUE, font=("Segoe UI", 8, "bold"))

    def _draw_performance_graphs(self) -> None:
        history = self.performance_history
        score_canvas, speed_canvas = self.score_graph, self.speed_graph
        for canvas in (score_canvas, speed_canvas):
            canvas.delete("all")
        score_width, score_height = max(100, score_canvas.winfo_width()), max(100, score_canvas.winfo_height())
        speed_width, speed_height = max(100, speed_canvas.winfo_width()), max(100, speed_canvas.winfo_height())
        if not history:
            for canvas, width, height in ((score_canvas, score_width, score_height),
                                          (speed_canvas, speed_width, speed_height)):
                canvas.create_text(width / 2, height / 2, text="No capture data yet",
                                   fill=MUTED, font=("Segoe UI", 9))
            return
        left, right, top, bottom = 42, score_width - 12, 16, score_height - 28
        for mark in (0, 0.5, 1):
            y = bottom - mark * (bottom - top)
            score_canvas.create_line(left, y, right, y, fill="#26354b")
            score_canvas.create_text(left - 7, y, text=f"{mark * 100:.0f}", anchor="e",
                                     fill=MUTED, font=("Segoe UI", 7))
        points = []
        for i, item in enumerate(history):
            x = left + (right - left) * (i / max(1, len(history) - 1))
            y = bottom - np.clip(item["score"], 0, 1) * (bottom - top)
            points.append((x, y))
        for first, second in zip(points, points[1:]):
            score_canvas.create_line(*first, *second, fill=BLUE, width=2)
        for i, (x, y) in enumerate(points, start=1):
            score_canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill=BLUE, outline="")
            score_canvas.create_text(x, min(bottom + 12, y + 14), text=str(i),
                                     fill=MUTED, font=("Segoe UI", 7))
        speed_left, speed_right = 48, speed_width - 14
        speed_top, speed_bottom = 16, speed_height - 34
        max_duration = max(item["duration"] for item in history) or 1
        max_ms = max(item["match_seconds"] * 1000 for item in history) or 1
        for mark in (0, 0.5, 1):
            y = speed_bottom - mark * (speed_bottom - speed_top)
            speed_canvas.create_line(speed_left, y, speed_right, y, fill="#26354b")
            speed_canvas.create_text(speed_left - 7, y, text=f"{mark * max_ms:.0f}ms", anchor="e",
                                     fill=MUTED, font=("Segoe UI", 7))
        for item in history:
            x = speed_left + np.clip(item["duration"] / max_duration, 0, 1) * (speed_right - speed_left)
            y = speed_bottom - np.clip(item["match_seconds"] * 1000 / max_ms, 0, 1) * (speed_bottom - speed_top)
            speed_canvas.create_oval(x - 5, y - 5, x + 5, y + 5, fill=ACCENT, outline="")
            speed_canvas.create_text(x, min(speed_bottom + 14, y + 14),
                                     text=f"{item['duration']:.0f}s", fill=MUTED,
                                     font=("Segoe UI", 7))
        speed_canvas.create_text((speed_left + speed_right) / 2, speed_height - 8,
                                 text="Capture duration →", fill=MUTED, font=("Segoe UI", 7))

    def _import_audio(self):
        paths = filedialog.askopenfilenames(title="Import ringtone audio",
            filetypes=[("Audio files", "*.wav *.flac *.ogg *.aiff *.aif *.mp3"), ("All files", "*.*")])
        if not paths:
            return
        self._set_busy(True)
        self.status.configure(text=f"●  Building fingerprints for {len(paths)} file(s)…", fg=BLUE, bg="#17243a")
        threading.Thread(target=self._import_worker, args=(paths,), daemon=True).start()

    def _import_worker(self, paths: tuple[str, ...]) -> None:
        added, failures = [], []
        for path in paths:
            try:
                name, _ = add_audio(path)
                added.append(name)
            except Exception as error:
                failures.append(f"{path}: {error}")
        self.root.after(0, lambda: self._finish_import(added, failures))

    def _finish_import(self, added: list[str], failures: list[str]) -> None:
        self._set_busy(False)
        self._refresh_library()
        if failures:
            messagebox.showwarning("Import complete", "\n".join(failures[:5]))
        self.status.configure(text=f"●  Added {len(added)} reference track(s). Fingerprints are saved locally.",
                              fg=ACCENT, bg="#102a2a")

    def _refresh_library(self):
        self.library = load_library()
        count = len(self.library)
        self.library_count.configure(text=f"{count} reference track{'s' if count != 1 else ''}")
        self.library_label.configure(text=f"REFERENCE LIBRARY  ·  {count} TRACK{'S' if count != 1 else ''}")


def main() -> None:
    root = tk.Tk()
    RingtoneApp(root)
    root.mainloop()
