import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass


@dataclass
class WalkabilityStep:
    t: float
    mu: float | None
    slip: float | None
    est_walkable: bool | None
    accepted: bool | None  # True if sample passed gating, False if rejected
    scratch_id: int


class WalkabilityLogger:
    """Lightweight logger and visualizer for scratch-based walkability.

    - Logs time, instantaneous mu and slip (when available), and a running
      threshold-based estimate over time.
    - Can render a live plot and also produce a final figure at the end.
    """

    def __init__(self, scene_name: str, live: bool = True):
        self.scene_name = scene_name
        self.live = live
        self.steps: list[WalkabilityStep] = []
        self._scratch_id = 0
        self._fig = None
        self._ax = None
        self._last_live_update_step = -9999

    def start_scratch(self):
        self._scratch_id += 1

    def log_step(self, t: float, mu: float | None, slip: float | None, est_walkable: bool | None, accepted: bool | None):
        self.steps.append(WalkabilityStep(
            t=t, mu=mu, slip=slip, est_walkable=est_walkable, accepted=accepted, scratch_id=self._scratch_id
        ))

    def end_scratch(self, final_walkable: bool | None, overwrite_all: bool = False):
        # Optionally annotate last sample of this scratch with the final decision
        if final_walkable is None:
            return
        for i in range(len(self.steps) - 1, -1, -1):
            if self.steps[i].scratch_id == self._scratch_id:
                if overwrite_all:
                    j = i
                    while j >= 0 and self.steps[j].scratch_id == self._scratch_id:
                        self.steps[j].est_walkable = final_walkable
                        j -= 1
                else:
                    # Mark the last sample of this scratch
                    self.steps[i].est_walkable = final_walkable
                break

    def _ensure_axes(self):
        if self._fig is None or self._ax is None:
            self._fig, self._ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
            self._fig.suptitle(f"Walkability over time | Scene: {self.scene_name}")
            self._ax[0].set_ylabel("mu (inst)")
            self._ax[1].set_ylabel("slip [m/s]")
            self._ax[2].set_ylabel("walkable")
            self._ax[2].set_xlabel("time [s]")

    def _plot(self):
        self._ensure_axes()
        t = np.array([s.t for s in self.steps]) if self.steps else np.array([])
        mu = np.array([s.mu if s.mu is not None else np.nan for s in self.steps])
        slip = np.array([s.slip if s.slip is not None else np.nan for s in self.steps])
        walk = np.array([1.0 if s.est_walkable else 0.0 if s.est_walkable is not None else np.nan for s in self.steps])
        acc = np.array([1.0 if (s.accepted is True) else 0.0 if (s.accepted is False) else np.nan for s in self.steps])

        for ax in self._ax:
            ax.cla()

        # Plot accepted vs rejected points differently for mu
        mask_acc = np.isfinite(mu) & (acc == 1.0)
        mask_rej = np.isfinite(mu) & (acc == 0.0)
        self._ax[0].plot(t[mask_acc], mu[mask_acc], color="tab:blue", label="mu (accepted)")
        self._ax[0].scatter(t[mask_rej], mu[mask_rej], color="gray", s=10, marker="x", alpha=0.6, label="mu (rejected)")
        self._ax[0].legend(loc="upper right")

        # Plot accepted vs rejected points differently for slip
        self._ax[1].plot(t[mask_acc], slip[mask_acc], color="tab:orange", label="slip (accepted)")
        self._ax[1].scatter(t[mask_rej], slip[mask_rej], color="gray", s=10, marker="x", alpha=0.6, label="slip (rejected)")
        self._ax[1].legend(loc="upper right")

        self._ax[2].step(t, walk, where="post", color="tab:green", label="walkable")
        self._ax[2].set_yticks([0, 1])
        self._ax[2].set_yticklabels(["No", "Yes"])
        self._ax[2].legend(loc="upper right")

        for ax in self._ax:
            ax.grid(True, alpha=0.3)

        self._fig.tight_layout(rect=[0, 0.03, 1, 0.95])

    def maybe_live_draw(self, step_num: int, every: int = 50):
        if not self.live:
            return
        if step_num - self._last_live_update_step < every:
            return
        self._last_live_update_step = step_num
        self._plot()
        plt.pause(0.001)

    def plot_final(self, save_path: str | None = None, show: bool = True):
        if not self.steps:
            return
        self._plot()
        if save_path is not None:
            self._fig.savefig(save_path, dpi=150)
        if show:
            plt.show()
