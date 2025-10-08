import multiprocessing as mp
import time
from dataclasses import dataclass


@dataclass
class WalkLogSample:
    t: float
    mu: float | None
    slip: float | None
    est_walkable: bool | None
    accepted: bool | None


def _plotter_proc(queue: mp.Queue, scene_name: str, update_period_s: float = 0.2, figsize: tuple[float, float] | None = None):
    """Matplotlib live plotter running in a separate process.

    Receives WalkLogSample objects via `queue` and updates a simple 3-panel
    plot (mu, slip, walkable). Decouples GUI event loop from the simulator
    to avoid clashes with MuJoCo's viewer.
    """
    import matplotlib
    try:
        matplotlib.use("TkAgg", force=True)  # prefer interactive backend if available
    except Exception:
        pass
    import matplotlib.pyplot as plt
    import numpy as np

    plt.ion()
    if figsize is None:
        figsize = (9.0, 7.0)
    fig, ax = plt.subplots(3, 1, figsize=figsize, sharex=True)
    fig.suptitle(f"Walkability over time | Scene: {scene_name}")
    ax[0].set_ylabel("mu (inst)")
    ax[1].set_ylabel("slip [m/s]")
    ax[2].set_ylabel("walkable")
    ax[2].set_xlabel("time [s]")

    manager = plt.get_current_fig_manager()
    try:
        window = getattr(manager, "window", None)
        if window is not None:
            if hasattr(window, "resizable"):
                window.resizable(True, True)
            if hasattr(window, "setMinimumSize"):
                window.setMinimumSize(480, 320)
            if hasattr(window, "setMaximumSize"):
                # 16777215 is Qt's "no limit" value; fall back gracefully if unsupported.
                try:
                    window.setMaximumSize(16777215, 16777215)
                except Exception:
                    pass
    except Exception:
        pass

    t_arr, mu_arr, slip_arr, walk_arr, acc_arr = [], [], [], [], []
    last_update = 0.0

    def redraw():
        t = np.array(t_arr, dtype=float) if t_arr else np.array([])
        mu = np.array([m if m is not None else np.nan for m in mu_arr])
        slip = np.array([s if s is not None else np.nan for s in slip_arr])
        walk = np.array([1.0 if w else 0.0 if (w is not None) else np.nan for w in walk_arr])
        acc = np.array([1.0 if (a is True) else 0.0 if (a is False) else np.nan for a in acc_arr])

        for a in ax:
            a.cla()

        mask_acc = np.isfinite(mu) & (acc == 1.0)
        mask_rej = np.isfinite(mu) & (acc == 0.0)
        ax[0].plot(t[mask_acc], mu[mask_acc], color="tab:blue", label="mu (accepted)")
        ax[0].scatter(t[mask_rej], mu[mask_rej], color="gray", s=10, marker="x", alpha=0.6, label="mu (rejected)")
        ax[0].legend(loc="upper right")

        ax[1].plot(t[mask_acc], slip[mask_acc], color="tab:orange", label="slip (accepted)")
        ax[1].scatter(t[mask_rej], slip[mask_rej], color="gray", s=10, marker="x", alpha=0.6, label="slip (rejected)")
        ax[1].legend(loc="upper right")

        ax[2].step(t, walk, where="post", color="tab:green", label="walkable")
        ax[2].set_yticks([0, 1])
        ax[2].set_yticklabels(["No", "Yes"])
        ax[2].legend(loc="upper right")

        for a in ax:
            a.grid(True, alpha=0.3)

        fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.pause(0.001)

    running = True
    dirty = False
    while running:
        now = time.time()
        try:
            msg = queue.get(timeout=0.05)
        except Exception:
            msg = None

        if msg is not None:
            kind = msg[0]
            if kind == "data":
                sample: WalkLogSample = msg[1]
                t_arr.append(sample.t)
                mu_arr.append(sample.mu)
                slip_arr.append(sample.slip)
                walk_arr.append(sample.est_walkable)
                acc_arr.append(sample.accepted)
                dirty = True
            elif kind == "annot":
                final_walkable, overwrite_all = msg[1], msg[2]
                if overwrite_all:
                    idx = len(walk_arr) - 1
                    while idx >= 0 and walk_arr[idx] is None:
                        walk_arr[idx] = final_walkable
                        idx -= 1
                else:
                    if walk_arr:
                        walk_arr[-1] = final_walkable
                dirty = True
            elif kind == "close":
                running = False

        if dirty and (now - last_update) >= update_period_s:
            redraw()
            last_update = now
            dirty = False

    # Final draw before closing
    try:
        redraw()
    except Exception:
        pass


class LiveWalkPlotter:
    """Pushes walkability samples to a plotting process via Queue."""

    def __init__(self, scene_name: str, update_period_s: float = 0.2, figsize: tuple[float, float] | None = None):
        self._queue: mp.Queue = mp.Queue(maxsize=1000)
        self._proc = mp.Process(
            target=_plotter_proc,
            args=(self._queue, scene_name, update_period_s, figsize),
            daemon=True,
        )
        self._proc.start()

    def log_step(self, t: float, mu: float | None, slip: float | None, est_walkable: bool | None, accepted: bool | None):
        try:
            self._queue.put_nowait(("data", WalkLogSample(t, mu, slip, est_walkable, accepted)))
        except Exception:
            pass

    def annotate_final(self, final_walkable: bool | None, overwrite_all: bool = False):
        try:
            self._queue.put_nowait(("annot", final_walkable, overwrite_all))
        except Exception:
            pass

    def close(self):
        try:
            self._queue.put_nowait(("close", None))
        except Exception:
            pass
        try:
            self._proc.join(timeout=1.0)
        except Exception:
            pass
