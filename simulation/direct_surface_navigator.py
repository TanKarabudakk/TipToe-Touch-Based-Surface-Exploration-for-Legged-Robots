"""Direct, camera-free navigation helper for scripted surface checks.

This module keeps the high-level behaviour of ``AutonomousNavigator``—same
linear/ angular commands for walk, stance and turn phases—but removes the
camera dependency.  The navigator drives the robot straight towards a known
surface, triggers a scratch only when the configured scratch leg is in
contact with that surface, and, if the result is not walkable, generates a
simple lateral detour before resuming forward motion.

Nothing in the existing code base is modified.  Import this helper from the
simulation script you want to experiment with and plug it in place of the
camera-driven navigator.

Example (within ``simulation/simulation.py``)::

    from direct_surface_navigator import DirectSurfaceNavigator, SurfaceTarget

    navigator = DirectSurfaceNavigator(
        surfaces=[
            SurfaceTarget(name="tile1", center=(1.2, 0.55), forward_dir=(1.0, 0.0)),
        ],
        trigger_scratch_callback=trigger_scratch,  # existing helper
    )

    # Inside the simulation loop, replace the call to AutonomousNavigator:
    ref_base_lin_vel, ref_base_ang_vel = navigator.compute_command(
        env=env,
        sim_dt=float(simulation_dt),
    )

    # When a scratch result becomes available:
    navigator.on_scratch_result(env, result)

"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np


TriggerScratchCallback = Callable[[object], None]


@dataclass
class SurfaceTarget:
    """A scripted surface that the robot should visit and test.

    Attributes
    ----------
    name:
        Identifier used for debug printing.
    center:
        (x, y) coordinate of the surface centre in world frame.
    forward_dir:
        Desired direction of travel after the surface (unit or un-normalised).
        When the surface is deemed not walkable the detour is built using the
        perpendicular to this vector.
    approach_radius:
        Distance below which the navigator transitions to stance / scratch.
    arrival_tolerance:
        Distance used to decide whether the surface (or detour waypoint) has
        been reached.
    detour_offset:
        Lateral offset (metres) applied when planning a bypass for a
        non-walkable surface.
    detour_forward:
        Forward distance (metres) to travel while bypassing the obstacle before
        re-aligning with the nominal path.
    """

    name: str
    center: Sequence[float]
    forward_dir: Sequence[float]
    approach_radius: float = 0.55
    arrival_tolerance: float = 0.22
    detour_offset: float = 0.75
    detour_forward: float = 0.90

    def __post_init__(self) -> None:
        self.center = np.asarray(self.center, dtype=float)
        self.forward_dir = np.asarray(self.forward_dir, dtype=float)
        if self.center.shape != (2,):
            raise ValueError("surface centre must be a 2D coordinate")
        if self.forward_dir.shape != (2,):
            raise ValueError("forward_dir must be 2D")
        if np.linalg.norm(self.forward_dir) < 1e-6:
            raise ValueError("forward_dir must have non-zero magnitude")


@dataclass
class DirectSurfaceNavigator:
    """Camera-free navigator that mimics ``AutonomousNavigator`` behaviour."""

    surfaces: Iterable[SurfaceTarget]
    trigger_scratch_callback: TriggerScratchCallback | None = None
    walk_speed: float = 0.35
    turn_speed: float = float(np.pi / 4)
    stance_duration: float = 1.0
    post_detect_walk: float = 0.15
    turn_back_speed: float = 0.50
    turn_back_duration: float = 1.2
    slow_radius: float = 1.0
    yaw_gain: float = 2.0

    current_gait: str | None = field(default=None, init=False)
    _detour_side: float = field(default=1.0, init=False)
    _pending_surface: SurfaceTarget | None = field(default=None, init=False)
    _state: str = field(default="approach", init=False)
    _state_until: float = field(default=0.0, init=False)
    _turn_remaining: float = field(default=0.0, init=False)
    _turn_back_until: float = field(default=0.0, init=False)
    _last_anchor: np.ndarray | None = field(default=None, init=False)
    _detour_waypoints: list[np.ndarray] = field(default_factory=list, init=False)
    _surface_iter: Iterable[SurfaceTarget] = field(init=False)
    _active_surface: SurfaceTarget | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._surface_iter = iter(self.surfaces)
        self._promote_next_surface()

    # ------------------------------------------------------------------
    # Public API (mirrors AutonomousNavigator)
    # ------------------------------------------------------------------
    def on_scratch_result(self, env, result: dict) -> None:
        """Handle walkability decision after a scratch completes."""

        if self._active_surface is None:
            return
        walkable = bool(result.get("walkable", False))
        label = "walkable" if walkable else "NOT walkable"
        print(f"[direct-nav] Surface {self._active_surface.name}: {label}")

        now = float(getattr(env, "simulation_time", 0.0))
        if walkable:
            # Resume walking straight through the surface.
            self._state = "walk"
            self._state_until = now + max(self.post_detect_walk, 0.0)
        else:
            self._stage_detour(env)
            self._state = "detour"
        self._pending_surface = None

    def compute_command(self, env, sim_dt: float) -> tuple[np.ndarray, float]:
        """Return (ref_base_lin_vel, ref_base_ang_vel) for the current state."""

        base_pos = np.asarray(env.base_pos[:2], dtype=float)
        base_yaw = float(env.base_ori_euler_xyz[2])
        if self._last_anchor is None:
            self._last_anchor = base_pos.copy()
        now = float(getattr(env, "simulation_time", 0.0))

        if self._state == "walk":
            if now >= self._state_until:
                self._state = "approach"
            else:
                return self._forward_command(base_yaw), 0.0

        if self._state == "turn":
            return self._turn_command(env, base_yaw, sim_dt)

        if self._state == "prep_stance":
            self._set_gait(env, "stance")
            if now >= self._state_until and self._scratch_contact(env):
                self._start_scratch(env)
                self._state = "scratch"
            return np.zeros(3), 0.0

        if self._state == "scratch":
            self._set_gait(env, "stance")
            if not getattr(env, "_scratch_mode", False):
                self._state = "await_result"
            return np.zeros(3), 0.0

        if self._state == "await_result":
            self._set_gait(env, "stance")
            return np.zeros(3), 0.0

        if self._state == "detour":
            waypoint = self._current_waypoint()
            if waypoint is None:
                self._promote_next_surface()
                return self._forward_command(base_yaw), 0.0
            cmd, arrived = self._go_to(base_pos, base_yaw, waypoint)
            if arrived:
                self._detour_waypoints.pop(0)
                if not self._detour_waypoints:
                    self._promote_next_surface()
            return cmd

        # Default: approach current surface (no camera detection).
        surface = self._active_surface
        if surface is None:
            return np.zeros(3), 0.0

        cmd, arrived = self._go_to(base_pos, base_yaw, surface.center)
        if arrived:
            self._pending_surface = surface
            self._state = "prep_stance"
            self._state_until = now + self.stance_duration
        return cmd

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _forward_command(self, base_yaw: float) -> np.ndarray:
        vx = self.walk_speed * np.cos(base_yaw)
        vy = self.walk_speed * np.sin(base_yaw)
        return np.array([vx, vy, 0.0])

    def _turn_command(self, env, base_yaw: float, sim_dt: float) -> tuple[np.ndarray, float]:
        self._set_gait(env, "trot")
        ang_vel = np.sign(self._detour_side) * self.turn_speed
        self._turn_remaining = max(self._turn_remaining - abs(ang_vel) * sim_dt, 0.0)
        vx = 0.0
        vy = 0.0
        if float(getattr(env, "simulation_time", 0.0)) < self._turn_back_until:
            vx = -self.turn_back_speed * np.cos(base_yaw)
            vy = -self.turn_back_speed * np.sin(base_yaw)
        if self._turn_remaining <= 1e-3:
            self._state = "approach"
            self._turn_back_until = 0.0
        return np.array([vx, vy, 0.0]), ang_vel

    def _go_to(
        self,
        base_xy: np.ndarray,
        base_yaw: float,
        waypoint: np.ndarray,
    ) -> tuple[tuple[np.ndarray, float], bool]:
        delta = waypoint - base_xy
        dist = float(np.linalg.norm(delta))
        desired_yaw = float(np.arctan2(delta[1], delta[0]))
        yaw_err = float(np.arctan2(np.sin(desired_yaw - base_yaw), np.cos(desired_yaw - base_yaw)))
        ang_vel = float(np.clip(self.yaw_gain * yaw_err, -self.turn_speed, self.turn_speed))
        heading_factor = max(0.0, np.cos(yaw_err))
        speed = self.walk_speed * heading_factor
        if dist < self.slow_radius:
            speed *= dist / self.slow_radius
        speed = float(np.clip(speed, 0.0, self.walk_speed))
        ref_lin_vel = np.array([speed * np.cos(desired_yaw), speed * np.sin(desired_yaw), 0.0])
        arrived = dist <= getattr(self._active_surface, "arrival_tolerance", 0.25)
        return (ref_lin_vel, ang_vel), arrived

    def _scratch_contact(self, env) -> bool:
        try:
            contact_state, *_ = env.feet_contact_state()
        except Exception:
            return False
        scratch_leg = getattr(env, "_scratch_leg", getattr(env, "_scratch_leg_default", "FR"))
        try:
            return bool(contact_state[scratch_leg])
        except Exception:
            return False

    def _start_scratch(self, env) -> None:
        if self.trigger_scratch_callback is None:
            raise RuntimeError(
                "trigger_scratch_callback is not set; please pass the existing"
                " trigger_scratch function when constructing the navigator"
            )
        try:
            env._scratch_forward_speed = 0.0
        except Exception:
            pass
        self.trigger_scratch_callback(env)

    def _set_gait(self, env, mode: str) -> None:
        if self.current_gait == mode:
            return
        if mode == "trot":
            cfg = {"type": 0, "duty_factor": 0.5, "step_freq": 2.5}
        elif mode == "stance":
            cfg = {"type": 7, "duty_factor": 0.5, "step_freq": 1.5}
        else:
            return
        try:
            env._update_controller_gait(cfg)
            self.current_gait = mode
        except Exception:
            pass

    def _current_waypoint(self) -> np.ndarray | None:
        return self._detour_waypoints[0] if self._detour_waypoints else None

    def _stage_detour(self, env) -> None:
        surface = self._active_surface
        if surface is None:
            return
        self._detour_waypoints.clear()
        forward = surface.forward_dir / np.linalg.norm(surface.forward_dir)
        perp = np.array([-forward[1], forward[0]]) * self._detour_side
        entry = surface.center + perp * surface.detour_offset
        exit_pt = surface.center + forward * surface.detour_forward + perp * surface.detour_offset
        self._detour_waypoints.extend([entry, exit_pt])
        self._detour_side *= -1.0
        self._turn_remaining = np.pi / 2
        self._turn_back_until = float(getattr(env, "simulation_time", 0.0)) + self.turn_back_duration
        self._state = "turn"

    def _promote_next_surface(self) -> None:
        try:
            self._active_surface = next(self._surface_iter)
        except StopIteration:
            self._active_surface = None
            self._state = "idle"
        else:
            self._state = "approach"
            self._pending_surface = None
            self._detour_waypoints.clear()

