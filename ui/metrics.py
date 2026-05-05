"""
from __future__ import annotations
metrics.py – Real-time matplotlib dashboard showing AI learning progress.

Runs in a *daemon* background thread (non-blocking).
Updates every UPDATE_INTERVAL seconds.

Plots:
  1. Episode reward over time
  2. Training loss over time
  3. Epsilon (exploration rate) over time
  4. AI vs Player lap comparison bar
"""

import threading
import time
import matplotlib
matplotlib.use("TkAgg")          # Use TkAgg backend (works headlessly on Windows)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
import numpy as np


UPDATE_INTERVAL = 2.0   # seconds between chart refreshes


class MetricsDashboard:
    """
    Launches a matplotlib window in a background thread.
    The game loop writes data via push_*() methods; the thread reads and plots.
    """

    def __init__(self):
        self._lock = threading.Lock()

        # Shared data (written by game thread, read by plot thread)
        self._rewards:  list[float] = []
        self._losses:   list[float] = []
        self._epsilons: list[float] = []
        self._player_laps: int      = 0
        self._ai_laps:     int      = 0

        self._running = False
        self._thread = None  # type: threading.Thread | None

    # ── Data push (called from game thread) ────────────────────────────────────

    def push_reward(self, r: float):
        with self._lock:
            self._rewards.append(r)

    def push_loss(self, l: float):
        with self._lock:
            self._losses.append(l)

    def push_epsilon(self, e: float):
        with self._lock:
            self._epsilons.append(e)

    def set_laps(self, player: int, ai: int):
        with self._lock:
            self._player_laps = player
            self._ai_laps     = ai

    # ── Background thread ──────────────────────────────────────────────────────

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread  = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def _run(self):
        try:
            plt.style.use("dark_background")
            fig = plt.figure(figsize=(11, 7), facecolor="#0a0c14")
            fig.canvas.manager.set_window_title("Smart Racing Rival – AI Dashboard")
            gs  = gridspec.GridSpec(2, 2, figure=fig,
                                    hspace=0.45, wspace=0.35,
                                    left=0.09, right=0.97,
                                    top=0.93,  bottom=0.08)

            ax_r = fig.add_subplot(gs[0, 0])
            ax_l = fig.add_subplot(gs[0, 1])
            ax_e = fig.add_subplot(gs[1, 0])
            ax_b = fig.add_subplot(gs[1, 1])

            ACCENT = "#5ac8ff"
            RED    = "#ff4444"
            GREEN  = "#50dc78"
            AMBER  = "#ffb730"
            BG     = "#0d1020"

            for ax in (ax_r, ax_l, ax_e, ax_b):
                ax.set_facecolor(BG)
                for sp in ax.spines.values():
                    sp.set_color("#1e2440")

            def _smooth(data, w=20):
                if len(data) < w:
                    return data
                return np.convolve(data, np.ones(w)/w, mode='valid').tolist()

            def update(_frame):
                with self._lock:
                    rewards  = list(self._rewards)
                    losses   = list(self._losses)
                    epsilons = list(self._epsilons)
                    p_laps   = self._player_laps
                    a_laps   = self._ai_laps

                # ── Reward chart ────────────────────────────────────────────
                ax_r.cla(); ax_r.set_facecolor(BG)
                ax_r.set_title("Episode Reward", color=ACCENT, fontsize=10, pad=4)
                ax_r.tick_params(colors="#6070a0", labelsize=7)
                ax_r.set_xlabel("Episode", color="#5060a0", fontsize=8)
                if rewards:
                    ax_r.plot(rewards, color="#304060", linewidth=0.8, alpha=0.5)
                    sm = _smooth(rewards)
                    ax_r.plot(range(len(rewards)-len(sm), len(rewards)),
                              sm, color=GREEN, linewidth=1.8)
                    ax_r.axhline(0, color="#303050", linewidth=0.6)

                # ── Loss chart ──────────────────────────────────────────────
                ax_l.cla(); ax_l.set_facecolor(BG)
                ax_l.set_title("Training Loss", color=ACCENT, fontsize=10, pad=4)
                ax_l.tick_params(colors="#6070a0", labelsize=7)
                ax_l.set_xlabel("Step", color="#5060a0", fontsize=8)
                if losses:
                    ax_l.plot(losses[-500:], color=RED,   linewidth=0.9, alpha=0.7)
                    sm = _smooth(losses[-500:])
                    ax_l.plot(range(len(losses[-500:])-len(sm), len(losses[-500:])),
                              sm, color=AMBER, linewidth=1.6)

                # ── Epsilon chart ────────────────────────────────────────────
                ax_e.cla(); ax_e.set_facecolor(BG)
                ax_e.set_title("Exploration (ε)", color=ACCENT, fontsize=10, pad=4)
                ax_e.tick_params(colors="#6070a0", labelsize=7)
                ax_e.set_xlabel("Step", color="#5060a0", fontsize=8)
                ax_e.set_ylim(0, 1.05)
                if epsilons:
                    ax_e.plot(epsilons, color=ACCENT, linewidth=1.4)
                    ax_e.fill_between(range(len(epsilons)), epsilons,
                                      alpha=0.15, color=ACCENT)
                    ax_e.axhline(0.25, color="#4050a0", linewidth=0.7,
                                 linestyle="--", label="exploit threshold")
                    ax_e.legend(fontsize=6, labelcolor="#8090c0")

                # ── Bar chart: laps ─────────────────────────────────────────
                ax_b.cla(); ax_b.set_facecolor(BG)
                ax_b.set_title("Laps Completed", color=ACCENT, fontsize=10, pad=4)
                ax_b.tick_params(colors="#6070a0", labelsize=8)
                bars = ax_b.bar(["Player", "AI"],
                                [max(p_laps, 0), max(a_laps, 0)],
                                color=[ACCENT, RED], width=0.5)
                for bar, val in zip(bars, [p_laps, a_laps]):
                    ax_b.text(bar.get_x() + bar.get_width()/2,
                              bar.get_height() + 0.05, str(val),
                              ha='center', color="white", fontsize=9)
                ax_b.set_ylim(0, max(max(p_laps, a_laps) + 2, 4))

                fig.canvas.draw_idle()

            ani = FuncAnimation(fig, update,
                                interval=int(UPDATE_INTERVAL*1000),
                                cache_frame_data=False)
            plt.show()
        except Exception as e:
            print(f"[Dashboard] Error: {e}")
