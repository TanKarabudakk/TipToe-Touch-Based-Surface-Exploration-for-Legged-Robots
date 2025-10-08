import numpy as np
#from typing import Optional, Dict, List
from typing import Optional, Dict, List, Union

from learning.walkability_inference import WalkabilitySequencePredictor
from learning.walkability_mlp_inference import WalkabilityMLPPredictor


# A problem atm is that all the tresholds are not learned but hand-tuned.
# So the walkability assessor is not adaptive to different terrains, though this proves that its possible to assess walkability
# based on proprioceptive feedback only.
class WalkabilityAssessor:
    def __init__(
        self,
        leg: str = "FR",
        # Minimum robust friction threshold for walkability decision.
        # Lowered to be less conservative on low-friction terrains.
        mu_min: float = 0.305725,
        slip_speed_max: float = 0.15,
        min_normal_force: float = 15.0,
        vz_speed_thresh: float = 0.05,
        min_contact_samples: int = 15,
        robust_percentile: float = 0.90,
#        ml_predictor: Optional[WalkabilitySequencePredictor] = None,
        ml_predictor: Optional[Union[WalkabilitySequencePredictor, WalkabilityMLPPredictor]] = None,
        ml_decision_threshold: float = 0.5,
        announce_ml_decisions: bool = True,
    ) -> None:
        self.leg = leg  # leg to monitor (FR in our case)
        self.mu_min = mu_min  # min robust friction (mu) to consider walkable
        self.slip_speed_max = slip_speed_max  # max average horizontal slip speed
        self._base_mu_min = float(mu_min)
        self._base_slip_speed_max = float(slip_speed_max)
        self.not_walkable_mu_max: float | None = None
        self.not_walkable_slip_speed_min: float | None = None
        self.min_normal_force = min_normal_force  # min normal force to accept sample
        self.vz_speed_thresh = vz_speed_thresh  # max |vz| to accept sample
        self.min_contact_samples = min_contact_samples  # min accepted samples required
        self.robust_percentile = robust_percentile  # quantile used for robust mu
        self.ml_predictor = ml_predictor
        self.ml_decision_threshold = float(ml_decision_threshold)
        self.announce_ml_decisions = bool(announce_ml_decisions)

        self._reset_buffers()

    def _reset_buffers(self) -> None:
        self.in_contact_samples = 0  # number of accepted (in-contact) samples
        self.mu_max = 0.0  # largest per-step mu seen
        self.mu_samples = []  # list of per-step mu values
        self.slip_speeds = []  # list of per-step horizontal speeds
        self.contact_normals = []  # for debugging
        self.sequence_steps: List[dict] = []  # sequence fed to ML predictor

    #Begin a new assessment by clearing all accumulated samples.
    def start(self) -> None:
        self._reset_buffers()


    # Accumulate metrics for a single time step.
    def update(
        self,
        foot_world_vel: np.ndarray,     # 3D foot velocity (m/s) in the world frame
        foot_grf_world: np.ndarray,     # 3D ground reaction force (N) in the world frame
        base_lin_vel: Optional[np.ndarray] = None,
        base_ang_vel: Optional[np.ndarray] = None,
        up_axis: np.ndarray = np.array([0.0, 0.0, 1.0]),    # 3D unit vector of the world up-axis used to project normal 
                                                            # force and split tangential components
    ) -> None:

        # Ensure we're working with 3D vectors to start with
        v = np.asarray(foot_world_vel).reshape(-1)
        f = np.asarray(foot_grf_world).reshape(-1)
        base_lin = np.asarray(base_lin_vel).reshape(-1) if base_lin_vel is not None else np.zeros(3)
        base_ang = np.asarray(base_ang_vel).reshape(-1) if base_ang_vel is not None else np.zeros(3)

        # Split force into normal (along up) and tangential (in-plane) parts
        # Use signed projection for tangential component, but magnitude for gating/mu
        fn_signed = float(np.dot(f, up_axis))    # can be negative depending on convention
        ft_vec = f - fn_signed * up_axis         # tangential force vector
        ft = float(np.linalg.norm(ft_vec))       # tangential force magnitude
        fn = abs(fn_signed)                      # use magnitude for gating and mu

        # Use only meaningful contact (Fn high) and low vertical speed (avoid swinging with no touching or sticking) 
        accepted = (fn > self.min_normal_force) and (abs(float(v[2])) <= self.vz_speed_thresh)
        if accepted:
            self.in_contact_samples += 1  # accepted sample
            mu = ft / max(fn, 1e-6)  # friction proxy F = mg where both m and g are forces
            self.mu_max = max(self.mu_max, mu) # keeps the largest mu seen so far, and since we defined it outside the main simulation function,
            # but its stateful aggregation :/
            self.mu_samples.append(mu)
            slip_speed = float(np.linalg.norm(v[:2]))  # horizontal speed
            self.slip_speeds.append(slip_speed) # grows by appending each new horizontal speed.
            #print(f"Accepted sample: fn={fn:.1f}, vz={v[2]:.2f}, mu={mu:.3f}, slip={slip_speed:.3f}") # to debug why samples are accepted
        else:
            #print(f"Rejected sample: fn={fn:.1f}, vz={v[2]:.2f}") # to debug why samples are rejected
            pass

        # for continuous storage in the jsonl file
        step_record = {
            "mu": float(ft / max(fn, 1e-6)),
            "slip": float(np.linalg.norm(v[:2])),
            "accepted": bool(accepted),
            "fn": float(fn),
            "ft": float(ft),
            "base_lin_vel": tuple(base_lin.tolist()),
            "base_ang_vel": tuple(base_ang.tolist()),
        }
        self.sequence_steps.append(step_record)

    # Finalize the decision and return summary statistics.
    def finalize(self) -> Dict[str, float | bool]:

        mean_slip = float(np.mean(self.slip_speeds)) if self.slip_speeds else 0.0  # avg slip
        mu_robust = float(np.quantile(self.mu_samples, self.robust_percentile)) if self.mu_samples else 0.0  # robust mu
        result = (mu_robust >= self.mu_min) and (mean_slip <= self.slip_speed_max)  
        # decision, is made using tresholds of min robust friction and max slip speed
        # where friction must be more or equal and slip speed less or equal
        summary = {
            "walkable": bool(result), # bool decision based on tresholds (T/F)
            "mu_max": float(self.mu_max), # maximum instantaneous friction estimate observed
            "mu_robust": float(mu_robust), # robust friction estimate (robust_percentile of mu samples)
            "mu90": float(mu_robust),
            "mean_slip_speed": float(mean_slip), # average horizontal slip speed during accepted contact
            "contact_samples": int(self.in_contact_samples), # number of accepted samples (after gating)
            "mu_min_threshold": float(self.mu_min), # echo of configured threshold
            "slip_speed_threshold": float(self.slip_speed_max), # echo of configured threshold
            "min_contact_samples": int(self.min_contact_samples), 
            "robust_percentile": float(self.robust_percentile), 
            "threshold_walkable": bool(result),
            "decision_source": "threshold",
        }
        if self.not_walkable_mu_max is not None or self.not_walkable_slip_speed_min is not None:
            summary["not_walkable_thresholds"] = {
                "mu_max": self.not_walkable_mu_max,
                "slip_speed_min": self.not_walkable_slip_speed_min,
            }
        if self.ml_predictor is not None and self.sequence_steps:
            try:
                ml_result = self.ml_predictor.predict(self.sequence_steps)
                ml_walkable = bool(ml_result.walkable_prob >= self.ml_decision_threshold)
                summary.update(
                    {
                        "ml_walkable_prob": float(ml_result.walkable_prob),
                        "ml_not_walkable_prob": float(ml_result.not_walkable_prob),
                        "ml_pred_walkable": ml_walkable,
                        "ml_decision_threshold": float(self.ml_decision_threshold),
                    }
                )
                summary["ml_reference_only"] = True
                if self.announce_ml_decisions:
                    checkpoint = getattr(self.ml_predictor, "checkpoint_path", "<unknown>")
                    print(
                        "Walkability decision from ML predictor "
                        f"({checkpoint}): walkable_prob={ml_result.walkable_prob:.3f} "
                        f">= {self.ml_decision_threshold:.2f}? {ml_walkable}"
                        + " [threshold-first]"
                    )
            except Exception as exc:
                summary["ml_error"] = str(exc)
        return summary

#    def attach_ml_predictor(self, predictor: WalkabilitySequencePredictor | None) -> None:
    def attach_ml_predictor(
        self,
        predictor: Optional[Union[WalkabilitySequencePredictor, WalkabilityMLPPredictor]],
    ) -> None:
        self.ml_predictor = predictor
        if predictor is None:
            self.mu_min = self._base_mu_min
            self.slip_speed_max = self._base_slip_speed_max
            self.not_walkable_mu_max = None
            self.not_walkable_slip_speed_min = None
            return

        mu_rec = getattr(predictor, "recommended_mu_min", None)
        if mu_rec is not None:
            try:
                mu_rec_f = float(mu_rec)
            except (TypeError, ValueError):
                mu_rec_f = None
            if mu_rec_f is not None:
                self.mu_min = (self._base_mu_min + mu_rec_f) / 2.0
        slip_rec = getattr(predictor, "recommended_slip_speed_max", None)
        if slip_rec is not None:
            try:
                slip_rec_f = float(slip_rec)
            except (TypeError, ValueError):
                slip_rec_f = None
            if slip_rec_f is not None:
                self.slip_speed_max = (self._base_slip_speed_max + slip_rec_f) / 2.0
        mu_not_rec = getattr(predictor, "recommended_not_walkable_mu_max", None)
        if mu_not_rec is not None:
            try:
                self.not_walkable_mu_max = float(mu_not_rec)
            except (TypeError, ValueError):
                self.not_walkable_mu_max = None
        else:
            self.not_walkable_mu_max = None

        slip_not_rec = getattr(
            predictor, "recommended_not_walkable_slip_speed_min", None
        )
        if slip_not_rec is not None:
            try:
                self.not_walkable_slip_speed_min = float(slip_not_rec)
            except (TypeError, ValueError):
                self.not_walkable_slip_speed_min = None
        else:
            self.not_walkable_slip_speed_min = None
