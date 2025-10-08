# Description: This script is used to simulate the full model of the robot in mujoco
import pathlib

# Authors:
# Giulio Turrisi, Daniel Ordonez, now Tan Karabudak
import time
from dataclasses import dataclass, field
from os import PathLike
from pprint import pprint
import importlib
import os
import random
import sys
from collections import deque
from typing import List

import cv2
import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R
from sklearn.preprocessing import StandardScaler
import sklearn

# Gym and Simulation related imports
from gym_quadruped.quadruped_env import QuadrupedEnv
from gym_quadruped.utils.mujoco.visual import render_sphere, render_vector
from gym_quadruped.utils.quadruped_utils import LegsAttr
from quadruped_pympc.interfaces.srbd_batched_controller_interface import SRBDBatchedControllerInterface
from tqdm import tqdm

# Helper functions for plotting
from quadruped_pympc.helpers.quadruped_utils import plot_swing_mujoco

from CameraDataCollector import CameraDataCollector
from walkability_assessor import WalkabilityAssessor
from walkability_logger import WalkabilityLogger
from walkability_dataset import WalkabilityDatasetWriter
from live_plot_proc import LiveWalkPlotter
try:
    from learning.walkability_inference import WalkabilitySequencePredictor
except Exception:
    WalkabilitySequencePredictor = None  # type: ignore

try:
    from learning.walkability_mlp_inference import WalkabilityMLPPredictor
except Exception:
    WalkabilityMLPPredictor = None  # type: ignore

# PyMPC controller imports
from quadruped_pympc.quadruped_pympc_wrapper import QuadrupedPyMPC_Wrapper
from traversability_score import traversability_score as TraversabilityScore


seen_surfaces = []
SURFACE_SIMILARITY_THRESHOLD = 0.20
def is_new_surface(features, seen, threshold=SURFACE_SIMILARITY_THRESHOLD):
    if not seen:
        return True
    return all(np.linalg.norm(features - s) > threshold for s in seen)


class AutonomousNavigator:
    """camera-driven autonomous walking (hopefully)"""

    def __init__(
        self,
        walk_speed: float = 0.35,
        turn_speed: float = np.pi / 4,
        stance_duration: float = 1.0,
        post_detect_walk: float = 1.0,
        turn_back_speed: float = 0.2,
        turn_back_duration: float = 1.0,
    ) -> None:
        self.walk_speed = float(walk_speed)
        self.turn_speed = float(abs(turn_speed))
        self.stance_duration = float(stance_duration)
        self.post_detect_walk = max(float(post_detect_walk), 0.0)
        self.turn_back_speed = max(float(turn_back_speed), 0.0)
        self.turn_back_duration = max(float(turn_back_duration), 0.0)
        self.state = "walk"
        self.state_until = 0.0
        self.turn_remaining = 0.0
        self.turn_direction = 1.0
        self.current_gait: str | None = None
        self.turn_back_until = 0.0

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


    def on_new_surface_detected(self, env, now: float) -> None:
        if self.state not in {"walk", "turn"}:
            return
        if self.post_detect_walk > 1e-6:
            self._set_gait(env, "trot")
            self.state = "post_walk"
            self.state_until = now + self.post_detect_walk
        else:
            self._set_gait(env, "stance")
            self.state = "prep_stance"
            self.state_until = now + self.stance_duration

    def on_scratch_result(self, env, result: dict) -> None:
        walkable = bool(result.get("walkable", False))
        if walkable:
            self.state = "walk"
            self._set_gait(env, "trot")
        else:
            self.state = "turn"
            self.turn_direction = 1.0
            self.turn_remaining = np.pi / 2
            now = float(getattr(env, "simulation_time", 0.0))
            if self.turn_back_duration > 1e-6:
                self.turn_back_until = now + self.turn_back_duration
            else:
                self.turn_back_until = now
            self._set_gait(env, "trot")

    def compute_command(self, env, base_yaw: float, sim_dt: float) -> tuple[np.ndarray, float]:
        scratch_mode = getattr(env, "_scratch_mode", False)
        sim_dt = float(sim_dt)

        if self.state == "walk":
            self._set_gait(env, "trot")
            vx = self.walk_speed * np.cos(base_yaw)
            vy = self.walk_speed * np.sin(base_yaw)
            return np.array([vx, vy, 0.0]), 0.0

        if self.state == "post_walk":
            if env.simulation_time >= self.state_until:
                self.state = "prep_stance"
                self.state_until = env.simulation_time + self.stance_duration
                self._set_gait(env, "stance")
                return np.zeros(3), 0.0
            self._set_gait(env, "trot")
            vx = self.walk_speed * np.cos(base_yaw)
            vy = self.walk_speed * np.sin(base_yaw)
            return np.array([vx, vy, 0.0]), 0.0

        if self.state == "prep_stance":
            self._set_gait(env, "stance")
            if env.simulation_time >= self.state_until and not scratch_mode:
                env._scratch_forward_speed = 0.0
                trigger_scratch(env)
                self.state = "scratch"
            return np.zeros(3), 0.0

        if self.state == "scratch":
            self._set_gait(env, "stance")
            if not scratch_mode:
                self.state = "await_result"
            return np.zeros(3), 0.0

        if self.state == "await_result":
            self._set_gait(env, "stance")
            return np.zeros(3), 0.0

        if self.state == "turn":
            self._set_gait(env, "trot")
            ang_vel = self.turn_direction * self.turn_speed
            self.turn_remaining = max(self.turn_remaining - abs(ang_vel) * sim_dt, 0.0)
            vx = 0.0
            vy = 0.0
            if self.turn_back_duration > 1e-6 and float(getattr(env, "simulation_time", 0.0)) < self.turn_back_until:
                vx = -self.turn_back_speed * np.cos(base_yaw)
                vy = -self.turn_back_speed * np.sin(base_yaw)
            if self.turn_remaining <= 1e-3:
                self.state = "walk"
                self.turn_back_until = 0.0
                return self.compute_command(env, base_yaw, sim_dt)
            return np.array([vx, vy, 0.0]), ang_vel

        # Fallback to walk
        self.state = "walk"
        return self.compute_command(env, base_yaw, sim_dt)


@dataclass
class PathNode:
    xy: np.ndarray
    name: str = ""
    requires_assessment: bool = False
    approach_radius: float = 0.75
    arrival_tolerance: float = 0.25
    stance_duration: float | None = None
    repeat_stance_duration: float | None = None
    post_result_hold: float | None = None
    metadata: dict[str, float] = field(default_factory=dict)
    scratch_started: bool = False
    assessed: bool = False
    walkable: bool | None = None
    skip: bool = False

    def __post_init__(self) -> None:
        self.xy = np.asarray(self.xy, dtype=float)
        if self.xy.shape != (2,):
            raise ValueError("Path waypoint requires 2D xy coordinates")
        self.metadata = dict(self.metadata)


class ScriptedPathNavigator:
    # Scripted navigator stopping at each surface for assessment

    def __init__(
        self,
        waypoints: list[dict],
        walk_speed: float = 0.3,
        turn_speed: float = np.pi / 4,
        approach_radius: float = 0.7,
        arrival_tolerance: float = 0.25,
        pre_scratch_stance: float = 0.8,
        pre_scratch_trot: float = 0.5,
        post_scratch_hold: float = 0.1,
        repeat_scratch_stance: float | None = None,
        detour_offset: float = 0.8,
        detour_forward: float = 0.9,
        yaw_gain: float = 2.0,
        slow_radius: float = 1.0,
        turn_soft_start_distance: float = 1.5,
        min_forward_heading: float = 1.0,
    ) -> None:
        self.walk_speed = max(float(walk_speed), 0.0)
        self.turn_speed = float(abs(turn_speed))
        self.yaw_gain = float(yaw_gain)
        self.slow_radius = max(float(slow_radius), 0.1)
        self.pre_scratch_stance = max(float(pre_scratch_stance), 0.0)
        self.pre_scratch_trot = max(float(pre_scratch_trot), 0.0)
        self.post_scratch_hold = max(float(post_scratch_hold), 0.0)
        self.repeat_scratch_stance = None if repeat_scratch_stance is None else max(float(repeat_scratch_stance), 0.0)
        self.detour_offset = max(float(detour_offset), 0.0)
        self.detour_forward = max(float(detour_forward), 0.0)
        self.approach_radius_default = max(float(approach_radius), 0.05)
        self.arrival_tolerance_default = max(float(arrival_tolerance), 0.05)
        self.path = self._build_path(waypoints)
        self.index = 0
        self.detour_queue: list[PathNode] = []
        self.state = "move"
        self.state_until = 0.0
        self._pending_surface: PathNode | None = None
        self._scratch_triggered = False
        self._scratch_default_reps = 3
        self._scratch_reps_goal = self._scratch_default_reps
        self._scratch_reps_done = 0
        self._surface_halfway_xy = None
        self._surface_selected_leg: str | None = None
        self._surface_prev_default_leg: str | None = None
        self.current_gait: str | None = None
        self._last_anchor: np.ndarray | None = None
        self._detour_side = 1.0
        self._pending_stance_hold: float | None = None
        self._surface_plan: dict[str, float | np.ndarray] | None = None
        self._surface_entry_xy: np.ndarray | None = None
        self._surface_back_targets: list[np.ndarray] = []
        self._post_return_hold: float = 0.0
        self._surface_turn_yaw: float | None = None
        self._surface_return_yaw: float | None = None
        self._surface_side_sign: float = 1.0
        self._surface_align_tol: float = 0.05
        self._surface_path_yaw: float | None = None
        self.turn_soft_start_distance = max(float(turn_soft_start_distance), 0.0)
        self.min_forward_heading = float(np.clip(min_forward_heading, 0.0, 1.0))

    # Build path from waypoints defined in the config.py
    def _build_path(self, waypoints: list[dict]) -> list[PathNode]:
        nodes: list[PathNode] = []
        for idx, raw in enumerate(waypoints):
            if not isinstance(raw, dict):
                raise ValueError(f"Waypoint {idx} must be a mapping.")
            if "xy" not in raw:
                raise ValueError(f"Waypoint {idx} missing 'xy'.")
            approach_radius = max(float(raw.get("approach_radius", self.approach_radius_default)), 0.05)
            arrival_tol = max(float(raw.get("arrival_tolerance", self.arrival_tolerance_default)), 0.05)
            stance_duration = raw.get("stance_duration", None)
            if stance_duration is not None:
                stance_duration = max(float(stance_duration), 0.0)
            repeat_stance = raw.get("repeat_stance_duration", None)
            if repeat_stance is not None:
                repeat_stance = max(float(repeat_stance), 0.0)
            post_hold = raw.get("post_result_hold", None)
            if post_hold is not None:
                post_hold = max(float(post_hold), 0.0)
            node = PathNode(
                xy=raw["xy"],
                name=str(raw.get("name", f"wp_{idx}")),
                requires_assessment=bool(raw.get("requires_assessment", False)),
                approach_radius=approach_radius,
                arrival_tolerance=arrival_tol,
                stance_duration=stance_duration,
                repeat_stance_duration=repeat_stance,
                post_result_hold=post_hold,
                metadata=raw.get("metadata", {}),
            )
            nodes.append(node)
        return nodes

    def _set_gait(self, env, mode: str) -> None: # in a similar way to the autonomous navigator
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

    @staticmethod
    def _wrap_angle(theta: float) -> float:
        return float(np.arctan2(np.sin(theta), np.cos(theta)))

    # Drive from base_xy to target_xy with max_speed, and  return (velocity vector, distance)
    def _drive_to_xy(self, base_xy: np.ndarray, target_xy: np.ndarray, max_speed: float) -> tuple[np.ndarray, float]:
        delta = np.asarray(target_xy, dtype=float) - np.asarray(base_xy, dtype=float)
        dist = float(np.linalg.norm(delta))
        if dist <= 1e-6 or max_speed <= 1e-6:
            return np.zeros(3), dist
        direction = delta / max(dist, 1e-6)
        speed = min(float(max_speed), self.walk_speed)
        return np.array([speed * direction[0], speed * direction[1], 0.0]), dist

    # Begin surface approach and scratch plan
    def _begin_surface_plan(self, target: PathNode, base_xy: np.ndarray, base_yaw: float) -> None:
        base_xy = np.asarray(base_xy, dtype=float)
        surface_meta = dict(target.metadata.get("surface", {}))
        surface_xy = np.asarray(surface_meta.get("xy", target.xy), dtype=float)
        halfway_xy = base_xy + 0.5 * (surface_xy - base_xy)
        # scratch_reps = int(surface_meta.get("scratch_repetitions", self._scratch_reps_goal))
        scratch_reps = int(surface_meta.get("scratch_repetitions", self._scratch_default_reps))
        self._scratch_reps_goal = max(1, scratch_reps)
        self._scratch_reps_done = 0
        self._surface_halfway_xy = halfway_xy.copy()
        corridor_dir = np.array([np.cos(base_yaw), np.sin(base_yaw)])
        perp_dir = np.array([-corridor_dir[1], corridor_dir[0]])
        side_hint = str(surface_meta.get("side", "auto")).lower()
        if side_hint.startswith("l"):
            side_sign = 1.0
        elif side_hint.startswith("r"):
            side_sign = -1.0
        else:
            side_metric = float(np.dot(surface_xy - base_xy, perp_dir))
            side_sign = 1.0 if side_metric >= 0.0 else -1.0
        align_tol = max(float(surface_meta.get("align_tolerance", 0.05)), 0.01)
        raw_approach_forward = max(float(surface_meta.get("approach_forward", 1.0)), 0.0)
        touch_offset = max(float(surface_meta.get("touch_offset", 0.0)), 0.0)
        approach_forward = raw_approach_forward
        approach_tol = max(float(surface_meta.get("approach_tolerance", 0.1)), 0.05)
        back_distance = max(float(surface_meta.get("back_distance", 0.5)), 0.0)
        back_lateral = max(float(surface_meta.get("back_lateral_offset", 0.35)), 0.0)
        back_tol = max(float(surface_meta.get("back_tolerance", 0.15)), 0.05)
        hold = target.stance_duration if target.stance_duration is not None else self.pre_scratch_stance
        self._surface_side_sign = float(side_sign)
        self._surface_selected_leg = "FR" if self._surface_side_sign >= 0.0 else "FL"
        self._surface_path_yaw = float(base_yaw)
        self._surface_turn_yaw = float(self._wrap_angle(base_yaw + side_sign * np.pi / 2))
        self._surface_return_yaw = float(self._wrap_angle(base_yaw))
        self._surface_align_tol = align_tol
        self._pending_stance_hold = max(float(hold), 0.0)
        self._pending_surface = target
        self._scratch_triggered = False
        self._post_return_hold = 0.0
        self._surface_plan = {
            "corridor_dir": corridor_dir,
            "perp_dir": perp_dir,
            "halfway_xy": halfway_xy,
            "approach_forward": approach_forward,
            "touch_offset": touch_offset,
            "approach_tol": approach_tol,
            "back_distance": back_distance,
            "back_lateral": back_lateral,
            "back_tol": back_tol,
        }
        self._surface_entry_xy = base_xy.copy()
        self._surface_back_targets = []

    # Clear all surface plan data after finishing with a surface
    # A helper func bc when we start with a new surface we want to clear all the previous data
    def _clear_surface_plan(self) -> None:
        self._pending_stance_hold = None
        self._surface_turn_yaw = None
        self._surface_return_yaw = None
        self._surface_path_yaw = None
        self._surface_plan = None
        self._surface_entry_xy = None
        self._surface_back_targets = []
        self._surface_halfway_xy = None
        self._surface_selected_leg = None
        self._surface_prev_default_leg = None

    # Gets the current target, either from detour queue (if our surface is walkable that is) or main path
    def _current_target(self) -> PathNode | None:
        while self.detour_queue and self.detour_queue[0].skip:
            self.detour_queue.pop(0)
        if self.detour_queue:
            return self.detour_queue[0]
        while self.index < len(self.path):
            node = self.path[self.index]
            if node.skip:
                self.index += 1
                continue
            return node
        return None

    # The main function to compute the command at each sim step
    def compute_command(self, env, base_yaw: float, sim_dt: float) -> tuple[np.ndarray, float]:
        del sim_dt
        base_xy = np.asarray(getattr(env, "base_pos", np.zeros(3))[:2], dtype=float)
        if self._last_anchor is None:
            self._last_anchor = base_xy.copy()
        now = float(getattr(env, "simulation_time", 0.0))

        # If we have a detour queued up, but no current target, plan a detour to the next path node
        if self.state == "surface_approach":
            plan = self._surface_plan
            if plan is None or self._surface_entry_xy is None or float(plan.get("approach_forward", 0.0)) <= 1e-6:
                self.state = "surface_turn"
            else:
                corridor_dir = np.asarray(plan["corridor_dir"], dtype=float)
                forward_distance = float(plan.get("approach_forward", 0.0))
                if forward_distance > 1e-6:
                    touch_offset = float(plan.get("touch_offset", 0.0))
                    if touch_offset > 0.0:
                        forward_distance = max(0.0, forward_distance - touch_offset)
                target_xy = np.asarray(self._surface_entry_xy, dtype=float) + corridor_dir * forward_distance
                tol = float(plan.get("approach_tol", 0.1))
                self._set_gait(env, "trot")
                ref_lin_vel, dist = self._drive_to_xy(base_xy, target_xy, self.walk_speed)
                yaw_target = self._surface_path_yaw if self._surface_path_yaw is not None else base_yaw
                yaw_err = self._wrap_angle(float(yaw_target) - base_yaw)
                ang_vel = float(np.clip(self.yaw_gain * yaw_err, -self.turn_speed, self.turn_speed))
                ang_vel = self._soften_turn_rate(ang_vel, dist)
                if dist <= tol:
                    self.state = "surface_turn"
                    return np.zeros(3), 0.0
                return ref_lin_vel, ang_vel

        # Turn to face the surface for scratching 
        if self.state == "surface_turn":
            self._set_gait(env, "trot")
            if self._surface_turn_yaw is None:
                self.state = "move"
            else:
                yaw_err = self._wrap_angle(self._surface_turn_yaw - base_yaw)
                if abs(yaw_err) <= self._surface_align_tol:
                    hold = self._pending_stance_hold if self._pending_stance_hold is not None else self.pre_scratch_stance
                    hold = max(float(hold), 0.0)
                    self._surface_turn_yaw = None
                    if self.pre_scratch_trot > 1e-6:
                        self.state = "pre_scratch_trot"
                        self.state_until = now + self.pre_scratch_trot
                        return np.zeros(3), 0.0
                    self.state = "pre_scratch"
                    self.state_until = now + hold
                    self._set_gait(env, "stance")
                    return np.zeros(3), 0.0
                ang_vel = float(np.clip(self.yaw_gain * yaw_err, -self.turn_speed, self.turn_speed))
                return np.zeros(3), ang_vel
        
        # If the surface is not walkable, back out to the detour path in a L parking like movement
        # Also existing in autonomous navigator
        if self.state == "surface_backout":
            plan = self._surface_plan
            if plan is None or not self._surface_back_targets:
                self.state = "surface_return_turn"
            else:
                self._set_gait(env, "trot")
                target_xy = np.asarray(self._surface_back_targets[0], dtype=float)
                ref_lin_vel, dist = self._drive_to_xy(base_xy, target_xy, self.walk_speed)
                yaw_target = self._surface_path_yaw if self._surface_path_yaw is not None else base_yaw
                yaw_err = self._wrap_angle(float(yaw_target) - base_yaw)
                ang_vel = float(np.clip(self.yaw_gain * yaw_err, -self.turn_speed, self.turn_speed))
                ang_vel = self._soften_turn_rate(ang_vel, dist)
                tol = float(plan.get("back_tol", 0.15))
                if dist <= tol:
                    self._surface_back_targets.pop(0)
                    if not self._surface_back_targets:
                        self._surface_return_yaw = float(self._surface_path_yaw if self._surface_path_yaw is not None else base_yaw)
                        self.state = "surface_return_turn"
                        return np.zeros(3), 0.0
                return ref_lin_vel, ang_vel

        # Turns to the original path direction after finishing with a surface (regardless of walkability)
        if self.state == "surface_return_turn":
            self._set_gait(env, "trot")
            if self._surface_return_yaw is None:
                self.state = "move"
            else:
                yaw_err = self._wrap_angle(self._surface_return_yaw - base_yaw)
                if abs(yaw_err) <= self._surface_align_tol:
                    self._clear_surface_plan()
                    hold_after = float(self._post_return_hold)
                    self._post_return_hold = 0.0
                    if hold_after > 1e-6:
                        self.state = "post_hold"
                        self.state_until = now + hold_after
                    else:
                        self.state = "move"
                    return np.zeros(3), 0.0
                ang_vel = float(np.clip(self.yaw_gain * yaw_err, -self.turn_speed, self.turn_speed))
                return np.zeros(3), ang_vel

        # If we are in pre-scratch trot, wait there until the time is up
        # because we want to trot for a moment before scratching for better foot placement
        if self.state == "pre_scratch_trot":
            self._set_gait(env, "trot")
            if now >= self.state_until:
                stance_hold = self._pending_stance_hold if self._pending_stance_hold is not None else self.pre_scratch_stance
                stance_hold = max(float(stance_hold), 0.0)
                self.state = "pre_scratch"
                self.state_until = now + stance_hold
                self._set_gait(env, "stance")
                return np.zeros(3), 0.0
            return np.zeros(3), 0.0

        # In pre-scratch state, we wait until the time is up and then trigger a scratch
        if self.state == "pre_scratch":
            self._set_gait(env, "stance")
            if (
                now >= self.state_until
                and not getattr(env, "_scratch_mode", False)
                and not self._scratch_triggered
                and self._scratch_reps_done < self._scratch_reps_goal
            ):
                try:
                    env._scratch_forward_speed = 0.0
                except Exception:
                    pass
                pending_leg = getattr(env, "_pending_scratch_leg", None) # to scratch left or right in autonomous mode
                if pending_leg is not None:
                    env._scratch_leg = pending_leg
                    try:
                        delattr(env, "_pending_scratch_leg")
                    except Exception:
                        pass
                # trigger_scratch(env)
                trigger_scratch(env)
                self._scratch_triggered = True
                self._pending_stance_hold = None
                self.state = "waiting_result"
            return np.zeros(3), 0.0

        if self.state == "waiting_result":
            self._set_gait(env, "stance")
            return np.zeros(3), 0.0

        if self.state == "post_hold":
            self._set_gait(env, "stance")
            if now >= self.state_until:
                self.state = "move"
            return np.zeros(3), 0.0

        if getattr(env, "_scratch_mode", False):
            self._set_gait(env, "stance")
            return np.zeros(3), 0.0

        target = self._current_target()
        if target is None:
            self._set_gait(env, "stance")
            return np.zeros(3), 0.0

        delta = target.xy - base_xy
        dist = float(np.linalg.norm(delta))

        # If we reach a target that requires assessment and we haven't assessed it yet, begins the scratch plan
        if target.requires_assessment and not target.assessed:
            if not target.scratch_started and dist <= max(target.approach_radius, target.arrival_tolerance * 1.1):
                target.scratch_started = True
                self._begin_surface_plan(target, base_xy, base_yaw)
                plan = self._surface_plan
                if plan is not None and float(plan.get("approach_forward", 0.0)) > 1e-6:
                    self.state = "surface_approach"
                else:
                    self.state = "surface_turn"
                return np.zeros(3), 0.0

        if dist <= target.arrival_tolerance:
            self._register_arrival(target)
            return self.compute_command(env, base_yaw, 0.0)

        desired_yaw = float(np.arctan2(delta[1], delta[0]))
        yaw_err = float(np.arctan2(np.sin(desired_yaw - base_yaw), np.cos(desired_yaw - base_yaw)))
        ang_vel = float(np.clip(self.yaw_gain * yaw_err, -self.turn_speed, self.turn_speed))
        ang_vel = self._soften_turn_rate(ang_vel, dist)

        heading_factor = self._compute_heading_factor(yaw_err, dist)
        speed = self.walk_speed * heading_factor
        if dist < self.slow_radius:
            speed *= dist / self.slow_radius
        speed = float(np.clip(speed, 0.0, self.walk_speed))

        ref_lin_vel = np.array([speed * np.cos(desired_yaw), speed * np.sin(desired_yaw), 0.0])
        self._set_gait(env, "trot")
        return ref_lin_vel, ang_vel

    # When we reach a target, we register the arrival and move to the next target
    def _register_arrival(self, node: PathNode) -> None:
        self._last_anchor = node.xy.copy()
        if self.detour_queue:
            self.detour_queue.pop(0)
        else:
            self.index += 1

    # Peek the next path node that is not skipped 
    def _peek_next_path(self, node: PathNode | None = None) -> PathNode | None:
        if node is None:
            idx = self.index
        else:
            try:
                idx = self.path.index(node) + 1
            except ValueError:
                idx = self.index
        while idx < len(self.path):
            nxt = self.path[idx]
            if nxt.skip:
                idx += 1
                continue
            return nxt
        return None

    # Plans a detour around a non-walkable surface 
    # which is a simple L parking like maneuver
    def _plan_detour(self, env, node: PathNode) -> None:
        base_xy = np.asarray(getattr(env, "base_pos", np.zeros(3))[:2], dtype=float)
        if self._last_anchor is None:
            self._last_anchor = base_xy.copy()
        forward_vec = node.xy - self._last_anchor
        next_node = self._peek_next_path(node)
        if next_node is not None:
            candidate = next_node.xy - node.xy
            if np.linalg.norm(candidate) > 1e-6:
                forward_vec = candidate
        if np.linalg.norm(forward_vec) < 1e-6:
            forward_vec = np.array([1.0, 0.0])
        forward_unit = forward_vec / max(np.linalg.norm(forward_vec), 1e-6)
        perp = np.array([-forward_unit[1], forward_unit[0]]) * self._detour_side
        self._detour_side *= -1.0
        offset = perp * self.detour_offset
        entry_xy = base_xy + offset
        exit_xy = node.xy + forward_unit * self.detour_forward + offset
        entry_node = PathNode(
            xy=entry_xy,
            name=f"{node.name}_detour_in",
            approach_radius=self.approach_radius_default,
            arrival_tolerance=self.arrival_tolerance_default,
        )
        exit_node = PathNode(
            xy=exit_xy,
            name=f"{node.name}_detour_out",
            approach_radius=self.approach_radius_default,
            arrival_tolerance=self.arrival_tolerance_default,
        )
        self.detour_queue = [entry_node, exit_node]
        self._last_anchor = base_xy.copy()
        self.state = "move"
        self.state_until = 0.0

    def _soften_turn_rate(self, ang_vel: float, distance: float) -> float:
        if self.turn_soft_start_distance <= 1e-6:
            return ang_vel
        if distance <= self.turn_soft_start_distance:
            return ang_vel
        scale = self.turn_soft_start_distance / max(distance, 1e-6)
        return ang_vel * scale

    def _compute_heading_factor(self, yaw_err: float, distance: float) -> float:
        raw = float(np.cos(yaw_err))
        heading = max(raw, 0.0)
        if heading <= 0.0:
            return 0.0
        if distance > self.turn_soft_start_distance and self.min_forward_heading > 0.0:
            heading = max(heading, self.min_forward_heading)
        return min(heading, 1.0)

    # When a new surface is detected, if we are in move state and the surface is not already being assessed, we begin the scratch plan
    def on_new_surface_detected(self, env, now: float) -> None:
        del env, now
        return

    # When we get a scratch result, we update the node metadata 
    # and decide the next state based on walkability and remaining attempts 
    # (this is important if scratch_repetitions > 1)
    def on_scratch_result(self, env, result: dict) -> None:
        if self._pending_surface is None:
            return
        node = self._pending_surface

        try:
            result.setdefault("surface_name", node.name)
        except Exception:
            pass

        node_results = node.metadata.setdefault("scratch_results", [])
        try:
            node_results.append(result)
        except Exception:
            pass
        self._scratch_reps_done += 1
        attempt_idx = int(self._scratch_reps_done)
        total_attempts = int(self._scratch_reps_goal)
        node.walkable = bool(result.get("walkable", False))
        label = "walkable" if node.walkable else "not walkable"
        print(f"[scripted-path] {node.name}: {label} (attempt {attempt_idx}/{total_attempts})")
        self._scratch_triggered = False
        hold = node.post_result_hold if node.post_result_hold is not None else self.post_scratch_hold
        hold = max(float(hold), 0.0)
        if attempt_idx < total_attempts:
            node.scratch_started = True
            now_time = float(getattr(env, "simulation_time", 0.0))
            stance_hold = node.repeat_stance_duration
            if stance_hold is None and self.repeat_scratch_stance is not None:
                stance_hold = self.repeat_scratch_stance
            if stance_hold is None:
                fallback = node.stance_duration if node.stance_duration is not None else self.pre_scratch_stance
                stance_hold = float(fallback)
            stance_hold = max(float(stance_hold), 0.0)
            self._pending_stance_hold = stance_hold
            self.state = "pre_scratch"
            self.state_until = now_time + stance_hold
            return
        node.assessed = True
        node.scratch_started = False
        self._pending_surface = None
        try:
            prev_default = getattr(self, "_surface_prev_default_leg", None)
            if prev_default is not None:
                env._scratch_leg_default = prev_default
                env._scratch_leg = prev_default
        except Exception:
            pass
        self._surface_prev_default_leg = None
        plan = self._surface_plan
        self._post_return_hold = hold
        base_xy_now = np.asarray(getattr(env, "base_pos", np.zeros(3))[:2], dtype=float)
        if node.walkable:
            if self._surface_path_yaw is not None:
                self._surface_return_yaw = float(self._surface_path_yaw)
            self._surface_turn_yaw = None
            self._surface_back_targets = []
            self.state = "surface_return_turn"
        else:
            self._surface_turn_yaw = None
            back_targets: list[np.ndarray] = []
            if plan is not None:
                corridor_dir = np.asarray(plan.get("corridor_dir", np.array([1.0, 0.0])), dtype=float)
                perp_dir = np.asarray(plan.get("perp_dir", np.array([0.0, 1.0])), dtype=float)
                back_distance = float(plan.get("back_distance", 0.5))
                back_lateral = float(plan.get("back_lateral", 0.35))
                if back_distance > 1e-6:
                    mid_xy = base_xy_now - corridor_dir * back_distance
                else:
                    mid_xy = base_xy_now.copy()
                exit_xy = mid_xy - self._surface_side_sign * back_lateral * perp_dir
                back_targets = [mid_xy, exit_xy]
            self._surface_back_targets = back_targets
            self._surface_return_yaw = float(self._surface_path_yaw if self._surface_path_yaw is not None else self._surface_return_yaw if self._surface_return_yaw is not None else 0.0)
            if not self._surface_back_targets:
                self.state = "surface_return_turn"
            else:
                self.state = "surface_backout"


def trot_stance_scratch_cycle(
    env,
    dt: float,
    walk_speed: float = 0.35,
    trot_duration: float = 0.5,
    stance_duration: float = 0.5,
) -> tuple[np.ndarray, float]:
    """This repeats a simple trot → stance → scratch -> repeat sequence."""

    def _set_gait(mode: str) -> None: # helper func to set gait in env, similar to the ones in the navigators
        try:
            current = getattr(env, "_tss_current_gait", None)
            if current == mode:
                return
            if mode == "trot":
                cfg = {"type": 0, "duty_factor": 0.5, "step_freq": 2.5}
            elif mode == "stance":
                cfg = {"type": 7, "duty_factor": 0.5, "step_freq": 1.5}
            else:
                return
            env._update_controller_gait(cfg)
            env._tss_current_gait = mode
        except Exception:
            pass

    now = float(getattr(env, "simulation_time", 0.0))
    state = getattr(env, "_tss_state", None)
    if state is None:
        state = {
            "phase": "trot",
            "phase_end": now + float(trot_duration),
            "scratch_started": False,
        }
        env._tss_state = state

    phase = state["phase"]

    if phase == "trot":
        _set_gait("trot")
        cmd = np.array([0.0, 0.0, 0.0])  # replace first entry with walk_speed to move forward while trotting
        if now >= state["phase_end"]:
            state["phase"] = "stance"
            state["phase_end"] = now + float(stance_duration)
        return cmd, 0.0

    if phase == "stance":
        _set_gait("stance")
        cmd = np.zeros(3)
        if now >= state["phase_end"]:
            state["phase"] = "scratch"
            state["scratch_started"] = False
        return cmd, 0.0

    if phase == "scratch":
        _set_gait("stance")
        cmd = np.zeros(3)
        if not state["scratch_started"]:
            try:
                env._scratch_forward_speed = 0.0
            except Exception:
                pass
            trigger_scratch(env)
            state["scratch_started"] = True
        if not getattr(env, "_scratch_mode", False):
            state["phase"] = "trot"
            state["phase_end"] = now + float(trot_duration)
        return cmd, 0.0

    # Safety fallback: reset to trot
    state["phase"] = "trot"
    state["phase_end"] = now + float(trot_duration)
    return trot_stance_scratch_cycle(env, dt, walk_speed, trot_duration, stance_duration)


def run_simulation(
    qpympc_cfg,
    process=0,
    num_episodes=500,
    num_seconds_per_episode=60,
    ref_base_lin_vel=(0.0, 4.0),
    ref_base_ang_vel=(-0.4, 0.4),
    friction_coeff=(0.5, 1.0),
    base_vel_command_type="human",
    seed=0,
    render=True,
    recording_path: PathLike = None,
    is_cam_det_true=False,  # If true, use camera-driven autonomy; else autonomus scripted walking without cam or scratching, random walking or manual walking
):
    np.set_printoptions(precision=3, suppress=True)
    np.random.seed(seed)
    seen_surfaces.clear()

    robot_name = qpympc_cfg.robot
    hip_height = qpympc_cfg.hip_height
    robot_leg_joints = qpympc_cfg.robot_leg_joints
    robot_feet_geom_names = qpympc_cfg.robot_feet_geom_names
    print(qpympc_cfg.simulation_params["scene"])
    scene_name = qpympc_cfg.simulation_params["scene"]
    simulation_dt = qpympc_cfg.simulation_params["dt"]
    # Plotting controls for traversability result visualization
    walk_live = bool(qpympc_cfg.simulation_params.get("walkability_live_plot", True))
    walk_live_every = int(qpympc_cfg.simulation_params.get("walkability_plot_interval", 200))
    walk_show_final = bool(qpympc_cfg.simulation_params.get("walkability_show_final", True))
    walk_save_final = bool(qpympc_cfg.simulation_params.get("walkability_save_final", True))
    walk_figsize_cfg = qpympc_cfg.simulation_params.get("walkability_live_figsize", (9.0, 7.0))
    try:
        walk_figsize = tuple(float(x) for x in walk_figsize_cfg)  # type: ignore[arg-type]
        if len(walk_figsize) != 2:
            raise ValueError
    except Exception:
        walk_figsize = (9.0, 7.0)

    # Save all observables available.
    state_obs_names = list(QuadrupedEnv.ALL_OBS)  # + list(IMU.ALL_OBS)

    # Create the quadruped robot environment -----------------------------------------------------------
    env = QuadrupedEnv(
        robot=robot_name,
        scene=scene_name,
        sim_dt=simulation_dt,
        ref_base_lin_vel=np.asarray(ref_base_lin_vel) * hip_height,  # pass a float for a fixed value
        ref_base_ang_vel=ref_base_ang_vel,  # pass a float for a fixed value
        ground_friction_coeff=friction_coeff,  # pass a float for a fixed value
        base_vel_command_type=base_vel_command_type,  # "forward", "random", "forward+rotate", "human"
        state_obs_names=tuple(state_obs_names),  # Desired quantities in the 'state' vec
    )

    # Expose sim dt and default scratch leg on env for utilities
    try:
        env._sim_dt = float(simulation_dt)
    except Exception:
        env._sim_dt = 0.002
    try:
        env._scratch_leg_default = str(qpympc_cfg.simulation_params.get('scratch_leg', 'FR'))
    except Exception:
        env._scratch_leg_default = 'FR'
    # Allow scratch kinematics tweaks from config without hardcoding values in the loop.
    try:
        env._scratch_forward_offset = float(qpympc_cfg.simulation_params.get('scratch_forward_offset', 0.06))
    except Exception:
        env._scratch_forward_offset = 0.06
    if qpympc_cfg.qpos0_js is not None:
        env.mjModel.qpos0 = np.concatenate((env.mjModel.qpos0[:7], qpympc_cfg.qpos0_js))

    env.reset(random=False)

    default_walk_speed = float(qpympc_cfg.simulation_params.get("autonomy_walk_speed", 0.35))
    default_turn_speed = float(qpympc_cfg.simulation_params.get("autonomy_turn_speed", np.pi / 4))
    default_stance_duration = float(qpympc_cfg.simulation_params.get("autonomy_stance_duration", 1.0))
    navigator: AutonomousNavigator | ScriptedPathNavigator = AutonomousNavigator(
        walk_speed=default_walk_speed,
        turn_speed=default_turn_speed,
        stance_duration=default_stance_duration,
        post_detect_walk=float(qpympc_cfg.simulation_params.get("autonomy_post_detect_walk", 1.0)),
        turn_back_speed=float(qpympc_cfg.simulation_params.get("autonomy_turn_back_speed", 0.2)),
        turn_back_duration=float(qpympc_cfg.simulation_params.get("autonomy_turn_back_duration", 1.0)),
    )

    # Check if scripted path mode is enabled in config
    scripted_path_mode = False
    global_script_toggle = bool(qpympc_cfg.simulation_params.get("scripted_navigation_enabled", False))
    scripted_cfg_raw = qpympc_cfg.simulation_params.get("scripted_path", None) if global_script_toggle else None
    if isinstance(scripted_cfg_raw, dict) and global_script_toggle:
        enabled_flag = scripted_cfg_raw.get("enabled", False)
        path_enabled = False
        if isinstance(enabled_flag, str):
            flag = enabled_flag.strip().lower()
            if flag == "auto":
                target_scene = str(scripted_cfg_raw.get("scene", "playground")).lower()
                path_enabled = str(scene_name).lower() == target_scene
            else:
                path_enabled = flag in {"true", "1", "yes", "y"}
        else:
            path_enabled = bool(enabled_flag)
        path_enabled = path_enabled and global_script_toggle
        waypoints_cfg = scripted_cfg_raw.get("waypoints", []) if path_enabled else []
        if waypoints_cfg:
            navigator = ScriptedPathNavigator(
                waypoints=waypoints_cfg,
                walk_speed=float(scripted_cfg_raw.get("walk_speed", default_walk_speed)),
                turn_speed=float(scripted_cfg_raw.get("turn_speed", default_turn_speed)),
                approach_radius=float(scripted_cfg_raw.get("approach_radius", 0.7)),
                arrival_tolerance=float(scripted_cfg_raw.get("arrival_tolerance", 0.25)),
                pre_scratch_stance=float(scripted_cfg_raw.get("pre_scratch_stance", default_stance_duration)),
                pre_scratch_trot=float(scripted_cfg_raw.get("pre_scratch_trot", 0.5)),
                post_scratch_hold=float(scripted_cfg_raw.get("post_scratch_hold", 0.4)),
                repeat_scratch_stance=scripted_cfg_raw.get("repeat_scratch_stance", None),
                detour_offset=float(scripted_cfg_raw.get("detour_offset", 0.8)),
                detour_forward=float(scripted_cfg_raw.get("detour_forward", 0.9)),
                yaw_gain=float(scripted_cfg_raw.get("yaw_gain", 2.0)),
                slow_radius=float(scripted_cfg_raw.get("slow_radius", 1.0)),
                turn_soft_start_distance=float(scripted_cfg_raw.get("turn_soft_start_distance", 1.5)),
                min_forward_heading=float(scripted_cfg_raw.get("min_forward_heading", 0.2)),
            )
            scripted_path_mode = True


    use_camera_autonomy = bool(is_cam_det_true and not scripted_path_mode)

    cam_image_size_cfg = qpympc_cfg.simulation_params.get("camera_image_size", (160, 120))
    try:
        cam_size_tuple = tuple(int(x) for x in cam_image_size_cfg)
        if len(cam_size_tuple) != 2:
            raise ValueError
    except Exception:
        cam_size_tuple = (160, 120)
    cam_sample_interval = max(int(qpympc_cfg.simulation_params.get("camera_sample_interval", 20)), 1)
    cam = CameraDataCollector(env.mjModel, camera_name="robotcam", image_size=cam_size_tuple)
    camera_last_sample_step = -cam_sample_interval
    # Walkability assessor which listens during scratch and computes stats
    # Uses robust thresholds by default unless ML inference is requested.
    walk_assessor = WalkabilityAssessor(leg="FR")
    cfg_use_ml_lstm = bool(qpympc_cfg.simulation_params.get("walkability_use_ml_lstm", False))
    cfg_use_ml_mlp = bool(qpympc_cfg.simulation_params.get("walkability_use_ml_mlp", False))
    env_flag = os.environ.get("WALK_ML_ASSESSOR")
    backend_override = (os.environ.get("WALK_ML_BACKEND") or "").strip().lower()
    use_ml_assessor = (cfg_use_ml_lstm or cfg_use_ml_mlp) if env_flag is None else env_flag == "1"
    if use_ml_assessor:
#        attempt_backends: list[str] = []
        attempt_backends: List[str] = []
        if backend_override == "mlp":
            attempt_backends = ["mlp", "lstm"]
        elif backend_override == "lstm":
            attempt_backends = ["lstm", "mlp"]
        else:
            if cfg_use_ml_mlp:
                attempt_backends.append("mlp")
            if cfg_use_ml_lstm:
                attempt_backends.append("lstm")
            if not attempt_backends:
                attempt_backends = ["lstm", "mlp"]

#        backend_errors: list[str] = []
        backend_errors: List[str] = []
        predictor_attached = False
        for backend in attempt_backends:
            if backend == "mlp":
                if WalkabilityMLPPredictor is None:
                    backend_errors.append("WalkabilityMLPPredictor unavailable; skipping MLP backend.")
                    continue
                ckpt_mlp = os.environ.get("WALK_MLP_CHECKPOINT") or qpympc_cfg.simulation_params.get(
                    "walkability_ml_mlp_checkpoint"
                )
                try:
                    ml_predictor = WalkabilityMLPPredictor(checkpoint_path=ckpt_mlp)
                    walk_assessor.attach_ml_predictor(ml_predictor)
                    print(f"MLP walkability predictor loaded from {ml_predictor.checkpoint_path}")
                    predictor_attached = True
                    break
                except Exception as exc:
                    backend_errors.append(f"Failed to load MLP walkability predictor: {exc}")
            elif backend == "lstm":
                if WalkabilitySequencePredictor is None:
                    backend_errors.append("WalkabilitySequencePredictor unavailable; skipping LSTM backend.")
                    continue
                ckpt_lstm = os.environ.get("WALK_ML_CHECKPOINT") or qpympc_cfg.simulation_params.get(
                    "walkability_ml_checkpoint"
                )
                try:
                    ml_predictor = WalkabilitySequencePredictor(checkpoint_path=ckpt_lstm)
                    walk_assessor.attach_ml_predictor(ml_predictor)
                    print(f"LSTM walkability predictor loaded from {ml_predictor.checkpoint_path}")
                    predictor_attached = True
                    break
                except Exception as exc:
                    backend_errors.append(f"Failed to load LSTM walkability predictor: {exc}")
        if not predictor_attached and backend_errors:
            for msg in backend_errors:
                print(msg)
    # Live and final plotting of walkability-related values
    wlog = WalkabilityLogger(scene_name=scene_name, live=walk_live)
    # Dataset collection across runs which enables us to collect datas for training from multiple scenes inn one .jsonl file
    walk_dataset_enabled = bool(qpympc_cfg.simulation_params.get("walkability_dataset_enabled", True))
    dataset_dir = qpympc_cfg.simulation_params.get("walkability_dataset_dir", None)
    if dataset_dir is None:
        dataset_dir = str(pathlib.Path(__file__).parent / ".." / "datasets" / "walkability")
    run_id = f"{scene_name}_{time.strftime('%Y%m%d-%H%M%S')}_p{process}"
    dataset_noise_flag = qpympc_cfg.simulation_params.get("walkability_dataset_noise_enabled", True)  # set this true to add some noise to the dataset (data gets labeled without noise and then we add the noise)
    env_noise_flag = os.environ.get("WALK_DATASET_NOISE", "")
    if isinstance(dataset_noise_flag, str):
        dataset_noise_flag = dataset_noise_flag.lower() in {"1", "true", "yes", "on"}
    dataset_noise_enabled = bool(dataset_noise_flag) or env_noise_flag.lower() in {"1", "true", "yes", "on"}
    noise_params = qpympc_cfg.simulation_params.get("walkability_dataset_noise_params", None)
    noise_seed_cfg = qpympc_cfg.simulation_params.get("walkability_dataset_noise_seed", None)
    noise_seed = None
    if noise_seed_cfg is not None:
        seed_str = str(noise_seed_cfg).strip()
        if seed_str:
            noise_seed = int(seed_str)
    ds_writer = (
        WalkabilityDatasetWriter(
            root_dir=dataset_dir,
            scene=scene_name,
            run_id=run_id,
            noise_enabled=dataset_noise_enabled,
            noise_params=noise_params if isinstance(noise_params, dict) else None,
            noise_seed=noise_seed,
        )
        if walk_dataset_enabled
        else None
    )
    # When live plotting is enabled, create the live plotter process 
    # why we create a separate process when matplotlib runs? Because it takes over the main thread, so they must run as two concurrent processes
    live_plotter = None
    if walk_live:
        try:
            live_plotter = LiveWalkPlotter(
                scene_name=scene_name,
                update_period_s=max(0.05, walk_live_every * simulation_dt),
                figsize=walk_figsize,
            )
            # Disable in-thread pyplot updates; we'll publish to the process instead
            wlog.live = False
        except Exception:
            live_plotter = None
    prev_scratch_active = False
    ml_assessor_active = walk_assessor.ml_predictor is not None

    # Logging control: only print scratch outcome if True
    PRINT_ONLY_SCRATCH = True

    if render:
        env.render()  # Pass in the first render call any mujoco.viewer.KeyCallbackType

    # Initialization of variables used in the main control loop --------------------------------
    
    # Terrain classification (unsupervised)
    terrain_cls_enabled = bool(qpympc_cfg.simulation_params.get("terrain_classification_enabled", False))
    terrain_clf = None
    scaler = None
    warmup_steps = 0
    if terrain_cls_enabled:
        from AutoTerrainClassifier import AutoTerrainClassifier
        terrain_clf = AutoTerrainClassifier(n_classes=5)
        scaler = StandardScaler()
        warmup_steps = 200  # Collect initial data before predicting
    
    # Torque vector
    tau = LegsAttr(*[np.zeros((env.mjModel.nv, 1)) for _ in range(4)])
    # Torque limits
    tau_soft_limits_scalar = 0.9
    tau_limits = LegsAttr(
        FL=env.mjModel.actuator_ctrlrange[env.legs_tau_idx.FL] * tau_soft_limits_scalar,
        FR=env.mjModel.actuator_ctrlrange[env.legs_tau_idx.FR] * tau_soft_limits_scalar,
        RL=env.mjModel.actuator_ctrlrange[env.legs_tau_idx.RL] * tau_soft_limits_scalar,
        RR=env.mjModel.actuator_ctrlrange[env.legs_tau_idx.RR] * tau_soft_limits_scalar,
    )

    # Feet positions and Legs order
    feet_traj_geom_ids, feet_GRF_geom_ids = None, LegsAttr(FL=-1, FR=-1, RL=-1, RR=-1)
    legs_order = ["FL", "FR", "RL", "RR"]

    # Create HeightMap -----------------------------------------------------------------------
    if qpympc_cfg.simulation_params["visual_foothold_adaptation"] != "blind":
        from gym_quadruped.sensors.heightmap import HeightMap

        resolution_vfa = 0.04
        dimension_vfa = 7
        heightmaps = LegsAttr(
            FL=HeightMap(
                n=dimension_vfa, dist_x=resolution_vfa, dist_y=resolution_vfa, mj_model=env.mjModel, mj_data=env.mjData
            ),
            FR=HeightMap(
                n=dimension_vfa, dist_x=resolution_vfa, dist_y=resolution_vfa, mj_model=env.mjModel, mj_data=env.mjData
            ),
            RL=HeightMap(
                n=dimension_vfa, dist_x=resolution_vfa, dist_y=resolution_vfa, mj_model=env.mjModel, mj_data=env.mjData
            ),
            RR=HeightMap(
                n=dimension_vfa, dist_x=resolution_vfa, dist_y=resolution_vfa, mj_model=env.mjModel, mj_data=env.mjData
            ),
        )
    else:
        heightmaps = None

    # Quadruped PyMPC controller initialization -------------------------------------------------------------
    # mpc_frequency = qpympc_cfg.simulation_params["mpc_frequency"]
    quadrupedpympc_observables_names = (
        "ref_base_height",
        "ref_base_angles",
        "ref_feet_pos",
        "nmpc_GRFs",
        "nmpc_footholds",
        "swing_time",
        "phase_signal",
        "lift_off_positions",
        # "base_lin_vel_err",
        # "base_ang_vel_err",
        # "base_poz_z_err",
    )

    quadrupedpympc_wrapper = QuadrupedPyMPC_Wrapper(
        initial_feet_pos=env.feet_pos,
        legs_order=tuple(legs_order),
        feet_geom_id=env._feet_geom_id,
        quadrupedpympc_observables_names=quadrupedpympc_observables_names,
    )
    
    env.quadrupedpympc_wrapper = quadrupedpympc_wrapper

    env._update_controller_gait({
        'type': 0, #0 if is_cam_det_true else 7,  # full_stance
        'duty_factor': 0.5,
        'step_freq': 1.5
    })
    
    # Traversability assessor (tracking-error based)
    trav_scorer = TraversabilityScore(k=6.0, v_thr=0.25, filter_gain=0.98)
    trav_window = deque(maxlen=200)  # ~2s at 100Hz
    
    # Terrain-change -> stance -> scratch state machine
    prev_terrain_label = None
    terrain_mode = "idle"            # one of: idle, stance_hold, scratch
    stance_hold_time = 1.0           # seconds to hold full stance before scratch
    terrain_state_end = 0.0
    terrain_cooldown = 2.0           # min seconds between triggers
    last_terrain_trigger = -1e9
    
    
    
    # Data recording -------------------------------------------------------------------------------------------
    if recording_path is not None:
        from gym_quadruped.utils.data.h5py import H5Writer

        root_path = pathlib.Path(recording_path)
        root_path.mkdir(exist_ok=True)
        dataset_path = (
            root_path
            / f"{robot_name}/{scene_name}"
            / f"lin_vel={ref_base_lin_vel} ang_vel={ref_base_ang_vel} friction={friction_coeff}"
            / f"ep={num_episodes}_steps={int(num_seconds_per_episode // simulation_dt):d}.h5"
        )
        h5py_writer = H5Writer(
            file_path=dataset_path,
            env=env,
            extra_obs=None,  # TODO: Make this automatically configured. Not hardcoded
        )
        print(f"\n Recording data to: {dataset_path.absolute()}")
    else:
        h5py_writer = None

    # -----------------------------------------------------------------------------------------------------------
    RENDER_FREQ = 30  # Hz
    N_EPISODES = num_episodes
    save_data = True # if True, saves the data after each episode, else not

    
    # N_STEPS_PER_EPISODE changes total steps we take per EP
    N_STEPS_PER_EPISODE = int((num_seconds_per_episode // simulation_dt)) 
    last_render_time = time.time()
    stop_mode = False
    state_obs_history, ctrl_state_history = [], []
    for episode_num in range(N_EPISODES):
        ep_state_history, ep_ctrl_state_history, ep_time = [], [], []
        for a in tqdm(range(N_STEPS_PER_EPISODE), desc=f"Ep:{episode_num:d}-steps:", total=N_STEPS_PER_EPISODE):
            # Update value from SE or Simulator ----------------------
            feet_pos = env.feet_pos(frame="world")
            feet_vel = env.feet_vel(frame='world')
            hip_pos = env.hip_positions(frame="world")
            base_lin_vel = env.base_lin_vel(frame="world")
            base_ang_vel = env.base_ang_vel(frame="base") 
            # was "world", changed to "base" to match controller frame and fix rotation balance loss, 
            # recommended by Giulio Turrisi
            # to Tan Karabudak
            # (worked hehe)
            # meaning for base angular velocity now we use robot's local coordinates(base) instead of world coordinates(world)
            base_ori_euler_xyz = env.base_ori_euler_xyz
            base_pos = env.base_pos
            com_pos = env.com
            
            # Terrain classification (disabled unless enabled in config)
            if terrain_cls_enabled and terrain_clf is not None and scaler is not None:
                features = np.concatenate([
                    env.mjData.qvel,
                    np.array(env.feet_contact_state()[0].to_list()),
                    np.concatenate(env.feet_contact_state(ground_reaction_forces=True)[2].to_list())
                ])
                if env.step_num < warmup_steps:
                    # Initial data collection
                    try:
                        scaler.partial_fit(features.reshape(1, -1))
                    except Exception:
                        pass
                else:
                    # Predict and adapt
                    try:
                        scaled_features = scaler.transform(features.reshape(1, -1))
                        current_label = int(terrain_clf.predict(scaled_features))
                        # Update clustering
                        terrain_clf.update(scaled_features)
                        # Detect new terrain and schedule stance -> scratch (optional)
                        scratch_now = hasattr(env, "_scratch_mode") and bool(env._scratch_mode)
                        if prev_terrain_label is None:
                            prev_terrain_label = current_label
                        elif (current_label != prev_terrain_label 
                              and terrain_mode == "idle"
                              and (env.simulation_time - last_terrain_trigger) >= terrain_cooldown
                              and not scratch_now):
                            try:
                                env._update_controller_gait({'type': 0, 'duty_factor': 0.5, 'step_freq': 1.5})
                            except Exception:
                                pass
                            terrain_mode = "stance_hold"
                            terrain_state_end = env.simulation_time + stance_hold_time
                            last_terrain_trigger = env.simulation_time
                            prev_terrain_label = current_label
                            if not PRINT_ONLY_SCRATCH:
                                print(f"[TerrainChange] label -> {current_label}, stance {stance_hold_time:.1f}s then scratch")
                        if (not PRINT_ONLY_SCRATCH) and env.step_num % 100 == 0:
                            print(f"Terrain class: {current_label}")
                    except Exception:
                        pass

            # Get the reference base velocity in the world frame.
            # if terrain_mode in ("stance_hold", "scratch"):
            #     ref_base_lin_vel = np.array([0.0, 0.0, 0.0])
            #     ref_base_ang_vel = 0.0
            # else:
            #     ref_base_lin_vel, ref_base_ang_vel = random_mover(env, env.step_num, simulation_dt)

            if scripted_path_mode or use_camera_autonomy:
                ref_base_lin_vel, ref_base_ang_vel = navigator.compute_command(
                    env=env,
                    base_yaw=float(base_ori_euler_xyz[2]),
                    sim_dt=float(simulation_dt),
                )
            else:
                ref_base_lin_vel, ref_base_ang_vel = trot_stance_scratch_cycle(env, simulation_dt) # comment if using autonomous navigator
                #ref_base_lin_vel, ref_base_ang_vel = env.target_base_vel()

            # While performing a single-leg scratch, optionally inject a forward velocity
            if getattr(env, "_scratch_mode", False):
                try:
                    v_fwd = float(getattr(env, "_scratch_forward_speed", 0.0))
                except Exception:
                    v_fwd = 0.0
                if abs(v_fwd) > 1e-6:
                    yaw = float(base_ori_euler_xyz[2])
                    ref_base_lin_vel = np.array([v_fwd * np.cos(yaw), v_fwd * np.sin(yaw), 0.0])
                    ref_base_ang_vel = 0.0

            # Tracking-error traversability (continuous, gait-agnostic)
            try:
                score, v_err, v_err_f = trav_scorer.calculate_traversability(
                    np.asarray(ref_base_lin_vel), np.asarray(base_lin_vel)
                )
                trav_window.append(score)
                if (not PRINT_ONLY_SCRATCH) and env.step_num % 100 == 0 and len(trav_window) > 20:
                    mean_score = float(np.mean(trav_window))
                    label = "WALKABLE" if mean_score >= 0.4 else "NOT WALKABLE"
                    print(f"[TravScore] mean={mean_score:.2f} -> {label}")
            except Exception:
                pass
            
            # ref_base_lin_vel, ref_base_ang_vel = square_path_velocity_controller( 
            #     stop_mode=stop_mode,
            #     step_num=env.step_num,
            #     sim_dt=simulation_dt,
            #     forward_speed=0.2,
            #     turn_speed=np.pi/5,       
            #     side_duration=8.0,       
            #     turn_duration=2.0,
            #     scratch_mode=env._scratch_mode,
            # ) # Movement within a certain (squareish ehe) path
            # ref_base_lin_vel = np.asarray(ref_base_lin_vel) # Must be used for the square path controller.

            # rgb = cam.get_rgb(env.mjData)
            # depth = cam.get_depth(env.mjData)
            # seg = cam.get_segmentation(env.mjData)
            # bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            # cv2.imshow("Robot Camera", bgr)
            # cv2.waitKey(1) 

            # Get the inertia matrix
            if qpympc_cfg.simulation_params["use_inertia_recomputation"]:
                inertia = env.get_base_inertia().flatten()  # Reflected inertia of base at qpos, in world frame
            else:
                inertia = qpympc_cfg.inertia.flatten()

            # Get the qpos and qvel
            qpos, qvel = env.mjData.qpos, env.mjData.qvel
            # Idx of the leg
            legs_qvel_idx = env.legs_qvel_idx  # leg_name: [idx1, idx2, idx3] ...
            legs_qpos_idx = env.legs_qpos_idx  # leg_name: [idx1, idx2, idx3] ...
            joints_pos = LegsAttr(FL=legs_qvel_idx.FL, FR=legs_qvel_idx.FR, RL=legs_qvel_idx.RL, RR=legs_qvel_idx.RR)

            # Get Centrifugal, Coriolis, Gravity, Friction for the swing controller
            legs_mass_matrix = env.legs_mass_matrix
            legs_qfrc_bias = env.legs_qfrc_bias
            legs_qfrc_passive = env.legs_qfrc_passive

            # Compute feet jacobians
            feet_jac = env.feet_jacobians(frame='world', return_rot_jac=False)
            feet_jac_dot = env.feet_jacobians_dot(frame='world', return_rot_jac=False)

            # Quadruped PyMPC controller --------------------------------------------------------------
            tau = quadrupedpympc_wrapper.compute_actions(
                com_pos,
                base_pos,
                base_lin_vel,
                base_ori_euler_xyz,
                base_ang_vel,
                feet_pos,
                hip_pos,
                joints_pos,
                heightmaps,
                legs_order,
                simulation_dt,
                ref_base_lin_vel,
                ref_base_ang_vel,
                env.step_num,
                qpos,
                qvel,
                feet_jac,
                feet_jac_dot,
                feet_vel,
                legs_qfrc_passive,
                legs_qfrc_bias,
                legs_mass_matrix,
                legs_qpos_idx,
                legs_qvel_idx,
                tau,
                inertia,
                env.mjData.contact,
            )
            # Limit tau between tau_limits
            for leg in ["FL", "FR", "RL", "RR"]:
                tau_min, tau_max = tau_limits[leg][:, 0], tau_limits[leg][:, 1]
                tau[leg] = np.clip(tau[leg], tau_min, tau_max)

            # Set control and mujoco step -------------------------------------------------------------------------
            action = np.zeros(env.mjModel.nu)
            action = apply_scratch(env, tau)

            
            # Add action noise, but avoid disturbing deliberate scratch motion
            if not (hasattr(env, "_scratch_mode") and env._scratch_mode):
                action_noise = np.random.normal(0, 2, size=env.mjModel.nu)
                action += action_noise

            # Apply the action to the environment and evolve sim --------------------------------------------------
            state, reward, is_terminated, is_truncated, info = env.step(action=action)

            # We must check if we are to scratch a new surface
            # if is_cam_det_true:
            #     camera_due = (env.step_num - camera_last_sample_step) >= cam_sample_interval
            #     scratch_running = getattr(env, "_scratch_mode", False)
            #     if camera_due and not scratch_running:
            #         features = cam.get_surface_features(env.mjData)
            #         camera_last_sample_step = env.step_num

            #         # Check if surface is new (so to see if we have any idea about its walkability)
            #         if is_new_surface(features, seen_surfaces):
            #             seen_surfaces.append(np.copy(features))
            #             navigator.on_new_surface_detected(env, env.simulation_time)
            if use_camera_autonomy:
                camera_due = (env.step_num - camera_last_sample_step) >= cam_sample_interval
                scratch_running = getattr(env, "_scratch_mode", False)
                if camera_due and not scratch_running:
                    features = cam.get_surface_features(env.mjData)
                    camera_last_sample_step = env.step_num

                    if is_new_surface(features, seen_surfaces):
                        seen_surfaces.append(np.copy(features))
                        navigator.on_new_surface_detected(env, env.simulation_time)



            # Walkability assessment lifecycle around scratch ---------------------------------------
            scratch_active = hasattr(env, "_scratch_mode") and bool(env._scratch_mode)
            if scratch_active and not prev_scratch_active:
                walk_assessor.start()
                wlog.start_scratch()
                # Start dataset record for this scratch
                if ds_writer is not None:
                    try:
                        ds_writer.begin_scratch(episode=episode_num, start_step=env.step_num, leg=walk_assessor.leg)
                    except Exception:
                        pass
            if scratch_active:
                # Accumulate walkability stats for selected leg
                try:
                    _, _, feet_GRF = env.feet_contact_state(ground_reaction_forces=True)
                    feet_vel_world = env.feet_vel(frame='world')
                    leg_name = walk_assessor.leg
                    walk_assessor.update(
                        foot_world_vel=feet_vel_world[leg_name],
                        foot_grf_world=feet_GRF[leg_name],
                        base_lin_vel=base_lin_vel,
                        base_ang_vel=base_ang_vel,
                    )
                    # Compute instantaneous mu and slip, also calculating if they are accepted or not as data
                    up_axis = np.array([0.0, 0.0, 1.0])
                    v = np.asarray(feet_vel_world[leg_name]).reshape(-1)
                    f = np.asarray(feet_GRF[leg_name]).reshape(-1)
                    fn = float(np.dot(f, up_axis))
                    ft = float(np.linalg.norm(f - fn * up_axis))
                    mu_inst = ft / max(fn, 1e-6)
                    slip_inst = float(np.linalg.norm(v[:2]))
                    accepted = (fn > walk_assessor.min_normal_force) and (abs(float(v[2])) <= walk_assessor.vz_speed_thresh)

                    # Running threshold estimate using current buffers
                    mu_robust = float(np.quantile(walk_assessor.mu_samples, walk_assessor.robust_percentile)) if walk_assessor.mu_samples else None
                    mean_slip = float(np.mean(walk_assessor.slip_speeds)) if walk_assessor.slip_speeds else None
                    enough = walk_assessor.in_contact_samples >= walk_assessor.min_contact_samples
                    est_walk = None
                    if not ml_assessor_active and (mu_robust is not None) and (mean_slip is not None):
                        est_walk = bool((mu_robust >= walk_assessor.mu_min) and (mean_slip <= walk_assessor.slip_speed_max) and enough)

                    wlog.log_step(t=env.simulation_time, mu=mu_inst, slip=slip_inst, est_walkable=est_walk, accepted=accepted)
                    if ds_writer is not None and save_data:
                        try:
                            ds_writer.log_step(
                                t=env.simulation_time,
                                mu=mu_inst,
                                slip=slip_inst,
                                fn=fn,
                                ft=ft,
                                foot_vel=v.tolist(),
                                foot_grf=f.tolist(),
                                base_lin_vel=base_lin_vel.tolist(),
                                base_ang_vel=base_ang_vel.tolist(),
                                accepted=accepted,
                            )
                        except Exception:
                            pass
                    if live_plotter is not None:
                        live_plotter.log_step(t=env.simulation_time, mu=mu_inst, slip=slip_inst, est_walkable=est_walk, accepted=accepted)
                except Exception as e:
                    # Keep sim robust even if introspection fails
                    pass
            if (not scratch_active) and prev_scratch_active:
                # Scratch just ended
                result = walk_assessor.finalize()
                pending_surface = getattr(navigator, "_pending_surface", None)
                surface_name = None
                if pending_surface is not None:
                    surface_name = getattr(pending_surface, "name", None)
                if surface_name is None:
                    surface_name = result.get("surface_name")
                navigator.on_scratch_result(env, result)
                label = "WALKABLE" if result["walkable"] else "NOT WALKABLE"
                mu_str = f"mu90={result.get('mu_robust', 0.0):.2f}"
                surface_suffix = f" surface={surface_name}" if surface_name else ""
                scene_suffix = f" scene={scene_name}" if scene_name else ""
                print(
                    f"[Scratch] {label} | {mu_str} (>= {result['mu_min_threshold']:.2f}) "
                    f"mean_slip={result['mean_slip_speed']:.3f} (<= {result['slip_speed_threshold']:.3f}) "
                    f"samples={result['contact_samples']}" + scene_suffix + surface_suffix
                )
                # Annotate final decision on the logger
                overwrite_walk = result.get("decision_source") == "ml"
                wlog.end_scratch(final_walkable=result["walkable"], overwrite_all=overwrite_walk)
                if live_plotter is not None:
                    live_plotter.annotate_final(final_walkable=result["walkable"], overwrite_all=overwrite_walk)
                # Persist dataset record
                if ds_writer is not None:
                    try:
                        meta = {
                            "friction_coeff": list(friction_coeff) if isinstance(friction_coeff, (list, tuple)) else friction_coeff,
                            "ref_base_mode": str(base_vel_command_type),
                            "scratch_forward_speed": float(getattr(env, "_scratch_forward_speed", 0.0)),
                            "robot": robot_name,
                        }
                        ds_writer.end_scratch(result=result, meta=meta)
                    except Exception:
                        pass
            # Occasionally update live plot (if enabled)
            if live_plotter is None:
                wlog.maybe_live_draw(env.step_num, every=walk_live_every)
            # Update previous scratch state at the end of handling
            prev_scratch_active = scratch_active

            # Get Controller state observables
            ctrl_state = quadrupedpympc_wrapper.get_obs()

            # Store the history of observations and control -------------------------------------------------------
            base_poz_z_err = ctrl_state["ref_base_height"] - base_pos[2]
            ctrl_state["base_poz_z_err"] = base_poz_z_err

            ep_state_history.append(state)
            ep_time.append(env.simulation_time)
            ep_ctrl_state_history.append(ctrl_state)

            # Render only at a certain frequency -----------------------------------------------------------------
            if render and (time.time() - last_render_time > 1.0 / RENDER_FREQ or env.step_num == 1):
                _, _, feet_GRF = env.feet_contact_state(ground_reaction_forces=True)

                # Plot the swing trajectory
                feet_traj_geom_ids = plot_swing_mujoco(
                    viewer=env.viewer,
                    swing_traj_controller=quadrupedpympc_wrapper.wb_interface.stc,
                    swing_period=quadrupedpympc_wrapper.wb_interface.stc.swing_period,
                    swing_time=LegsAttr(
                        FL=ctrl_state["swing_time"][0],
                        FR=ctrl_state["swing_time"][1],
                        RL=ctrl_state["swing_time"][2],
                        RR=ctrl_state["swing_time"][3],
                    ),
                    lift_off_positions=ctrl_state["lift_off_positions"],
                    nmpc_footholds=ctrl_state["nmpc_footholds"],
                    ref_feet_pos=ctrl_state["ref_feet_pos"],
                    early_stance_detector=quadrupedpympc_wrapper.wb_interface.esd,
                    geom_ids=feet_traj_geom_ids,
                )

                # Update and Plot the heightmap
                if qpympc_cfg.simulation_params["visual_foothold_adaptation"] != "blind":
                    # if(stc.check_apex_condition(current_contact, interval=0.01)):
                    for leg_id, leg_name in enumerate(legs_order):
                        data = heightmaps[
                            leg_name
                        ].data  # .update_height_map(ref_feet_pos[leg_name], yaw=env.base_ori_euler_xyz[2])
                        if data is not None:
                            for i in range(data.shape[0]):
                                for j in range(data.shape[1]):
                                    heightmaps[leg_name].geom_ids[i, j] = render_sphere(
                                        viewer=env.viewer,
                                        position=([data[i][j][0][0], data[i][j][0][1], data[i][j][0][2]]),
                                        diameter=0.01,
                                        color=[0, 1, 0, 0.5],
                                        geom_id=heightmaps[leg_name].geom_ids[i, j],
                                    )

                # Plot the GRF
                for leg_id, leg_name in enumerate(legs_order):
                    feet_GRF_geom_ids[leg_name] = render_vector(
                        env.viewer,
                        vector=feet_GRF[leg_name],
                        pos=feet_pos[leg_name],
                        scale=np.linalg.norm(feet_GRF[leg_name]) * 0.005,
                        color=np.array([0, 1, 0, 0.5]),
                        geom_id=feet_GRF_geom_ids[leg_name],
                    )

                env.render()
                last_render_time = time.time()

            # Reset the environment if the episode is terminated ------------------------------------------------
            if env.step_num >= N_STEPS_PER_EPISODE or is_terminated or is_truncated:
                if is_terminated and (not PRINT_ONLY_SCRATCH):
                    print("Environment terminated")
                else:
                    state_obs_history.append(ep_state_history)
                    ctrl_state_history.append(ep_ctrl_state_history)     

                env.reset(random=True)
                quadrupedpympc_wrapper.reset(initial_feet_pos=env.feet_pos(frame="world"))
                
        if h5py_writer is not None:  # Save episode trajectory data to disk.
            ep_obs_history = collate_obs(ep_state_history)  # | collate_obs(ep_ctrl_state_history)
            ep_traj_time = np.asarray(ep_time)[:, np.newaxis]
            h5py_writer.append_trajectory(state_obs_traj=ep_obs_history, time=ep_traj_time)

    cv2.destroyAllWindows()

    # Final plot and save
    try:
        out_name = f"walkability_{scene_name}.png".replace(" ", "_")
        save_path = str(out_name) if walk_save_final else None
        wlog.plot_final(save_path=save_path, show=walk_show_final)
        if walk_save_final:
            print(f"Saved final walkability plot to: {out_name}")
    except Exception:
        pass

    # Close live plotter process if running
    try:
        if live_plotter is not None:
            live_plotter.close()
    except Exception:
        pass

    

    env.close()
    if h5py_writer is not None:
        return h5py_writer.file_path


def collate_obs(list_of_dicts) -> dict[str, np.ndarray]:

    # Collates a list of dictionaries containing observation names and numpy arrays
    # into a single dictionary of stacked numpy arrays.

    if not list_of_dicts:
        raise ValueError("Input list is empty.")

    # Get all keys (assumes all dicts have the same keys)
    keys = list_of_dicts[0].keys()

    # Stack the values per key
    collated = {key: np.stack([d[key] for d in list_of_dicts], axis=0) for key in keys}
    collated = {key: v[:, None] if v.ndim == 1 else v for key, v in collated.items()}
    return collated

def square_path_velocity_controller(
    stop_mode,
    step_num,
    sim_dt,
    forward_speed=0.4,
    turn_speed=np.pi/2,
    side_duration=5.0,
    turn_duration=3.0,
    scratch_mode=False,
):
    if stop_mode:
        return np.array([0.0, 0.0, 0.0]), 0.0

    segment_time = side_duration + turn_duration
    square_period = 4 * segment_time
    time = step_num * sim_dt
    time_in_cycle = time % square_period
    segment_index = int(time_in_cycle // segment_time)
    time_in_segment = time_in_cycle % segment_time

    if time_in_segment < side_duration:
        yaw_angle = segment_index * turn_speed
        rot = R.from_euler("z", yaw_angle)
        ref_base_lin_vel = rot.apply([forward_speed, 0.0, 0.0])
        ref_base_ang_vel = 0.0
    else:
        ref_base_lin_vel = np.array([0.0, 0.0, 0.0])
        ref_base_ang_vel = turn_speed / turn_duration

    return ref_base_lin_vel, ref_base_ang_vel


def apply_scratch(env, tau):
    action = np.concatenate([tau.FL, tau.FR, tau.RL, tau.RR]).flatten()

    if hasattr(env, "_scratch_mode") and env._scratch_mode:
        # fr_idx = env.legs_tau_idx.FR  
        leg_name = getattr(env, "_scratch_leg", getattr(env, "_scratch_leg_default", "FR"))
        try:
            leg_idx = getattr(env.legs_tau_idx, leg_name)
        except AttributeError:
            leg_idx = env.legs_tau_idx.FR
            leg_name = "FR"

        # Number of steps for one scratch cycle
        total_steps = 60

        # Scale joint perturbations with configurable forward offset (legacy baseline 6 cm).
        baseline_offset = 0.06
        try:
            forward_offset = float(getattr(env, "_scratch_forward_offset", baseline_offset))
        except Exception:
            forward_offset = baseline_offset
        scale = forward_offset / baseline_offset if baseline_offset > 0 else 1.0
        scale = float(np.clip(scale, 0.2, 3.0))

        if env._scratch_pos == 'forward':

            knee_angle = -10 * scale
            hip_angle = -10 * scale
            action[leg_idx[1]] += knee_angle
            action[leg_idx[2]] += hip_angle
            # Small additional lift while moving forward (keeps structure/actions intact)
            try:
                lift_amp = float(getattr(env, "_scratch_lift_amp", 5.0))  # in same units as existing increments
            except Exception:
                lift_amp = 5.0
            # Smooth bell curve across the forward half-step
            progress = max(min(env._scratch_step / max(total_steps, 1), 1.0), 0.0)
            w = np.sin(np.pi * progress) ** 2  # 0 at ends, peak at mid
            extra = lift_amp * w * scale
            # Apply extra in the same sign used above to lift the foot
            action[leg_idx[1]] += abs(extra)
            action[leg_idx[2]] += 0.5 * abs(extra)

        elif env._scratch_pos == 'backward':
            knee_angle = 10 * scale
            hip_angle = 10 * scale
            action[leg_idx[1]] += knee_angle
            action[leg_idx[2]] += hip_angle

        # Increment step counter
        env._scratch_step += 1  

        # After enough steps, toggle position or stop
        if env._scratch_step >= total_steps / 2:
            if env._scratch_pos == 'forward':
                env._scratch_pos = 'backward'
            else:
                env._scratch_mode = False  # end scratch after forward+backward
            env._scratch_step = 0

    else:
        # Default action
        action[env.legs_tau_idx.FL] = tau.FL
        action[env.legs_tau_idx.FR] = tau.FR
        action[env.legs_tau_idx.RL] = tau.RL
        action[env.legs_tau_idx.RR] = tau.RR

    return action




import random

def trigger_scratch(env):
    """Start a one-swing scratch on the designated leg (crawl-like)."""
    env._scratch_mode = True
    env._scratch_time = 0.0
    env._scratch_pos = 'forward'
    env._scratch_step = 0
    if not hasattr(env, "_scratch_leg"):
        env._scratch_leg = getattr(env, "_scratch_leg_default", "FR")


def trigger_crawl_scratch(env, leg: str | None = None, duty_factor: float | None = None, step_freq: float | None = None, forward_speed: float | None = None):
    env._scratch_mode = True
    env._scratch_time = 0.0
    env._scratch_leg = leg if leg is not None else getattr(env, "_scratch_leg_default", "FR")
    env._scratch_pos = 'forward'
    env._scratch_step = 0
    # Set forward velocity override for the duration of scratch
    try:
        if forward_speed is not None:
            env._scratch_forward_speed = float(forward_speed)
        else:
            # modest default forward speed
            env._scratch_forward_speed = 0.2
    except Exception:
        pass
    # Compute a crawl-like swing duration: T = (1 - duty) / freq
    try:
        if duty_factor is None or step_freq is None:
            # Default to config's 'crawl' timing if available, else safe fallbacks
            from quadruped_pympc import config as _cfg
            crawl_cfg = _cfg.simulation_params.get('gait_params', {}).get('crawl', None)
            if crawl_cfg is not None:
                duty_factor = float(crawl_cfg.get('duty_factor', 0.8))
                step_freq = float(crawl_cfg.get('step_freq', 0.5))
            else:
                duty_factor = 0.8
                step_freq = 0.5
        T_override = max((1.0 - float(duty_factor)) / max(float(step_freq), 1e-6), 0.1)
        env._scratch_period_override = float(T_override)
    except Exception:
        # If anything goes wrong, let the standard swing period apply
        if hasattr(env, "_scratch_period_override"):
            delattr(env, "_scratch_period_override")

# Random mover function for the random base velocity controller
# This function randomly selects actions for the robot, ensuring it follows certain rules
# to prevent conflicting movements and maintain a logical sequence of actions.
# It also handles corrective actions if the robot is in a pending state.
# It is here to help us create multiple and dynamcic actions for the robot
# without having to manually input them.

def random_mover(env, step_num, sim_dt, _forced_stop=False): # Not working, yet also not used

    # Initialize state once
    if not hasattr(env, "_rm_state"):
        env._rm_state = {
            "phase": None,            # current phase name
            "phase_end": 0.0,         # end time for current phase
            "dir_key": None,          # keycode for current direction
            "opp_key": None,          # opposite keycode for braking/neutralizing
            "next_press": 0.0,        # next time to (re)press key
            "press_period": 0.3,      # seconds between presses
            "press_count": 0,         # how many times we've pressed this dir in this phase
            "gait": None,             # cached gait state
            # neutralization sub-phase before starting a new movement
            "neutralizing": False,
            "neutral_key": None,
            "neutral_presses_left": 0,
            "neutral_next_press": 0.0,
            # pending phase to start after neutralization
            "pending_phase": None,
            "pending_phase_end": 0.0,
            "pending_dir_key": None,
            "pending_opp_key": None,
            "pending_press_period": 0.3,
        }

    st = env._rm_state
    t = step_num * sim_dt

    # If scratch is active, yield control (let apply_scratch drive the leg)
    if getattr(env, "_scratch_mode", False):
        return env.target_base_vel()

    # Map of actions and their keycodes (from gym_quadruped key handler)
    ACTION_KEYS = {
        "forward": 265,
        "backward": 264,
        "turn_left": 263,
        "turn_right": 262,
        "trot": ord("G"),
    }
    OPP_KEY = {
        "forward": ACTION_KEYS["backward"],
        "backward": ACTION_KEYS["forward"],
        "turn_left": ACTION_KEYS["turn_right"],
        "turn_right": ACTION_KEYS["turn_left"],
    }

    def ensure_trot():
        if st["gait"] != "trot":
            env._key_callback(ACTION_KEYS["trot"])  # switch gait
            st["gait"] = "trot"

    def schedule_neutralize(prev_phase: str | None):
        # Schedule opposite presses to cancel previous build-up before new move
        if prev_phase in ("forward", "backward", "turn_left", "turn_right") and st["press_count"] > 0:
            st["neutralizing"] = True
            st["neutral_key"] = OPP_KEY[prev_phase]
            st["neutral_presses_left"] = st["press_count"]
            st["neutral_next_press"] = t  # start immediately
            st["press_count"] = 0  # will be consumed by neutralization
            return True
        return False

    def start_new_phase():
        prev_phase = st["phase"]
        # Pick a new phase candidate
        phases = ["idle", "forward", "backward", "turn_left", "turn_right"]
        phase = random.choices(phases, weights=[0.2, 0.35, 0.1, 0.175, 0.175])[0]
        st["phase"] = phase if phase == "idle" else None  # defer movement until setup

        # Randomize duration and press cadence
        if phase == "idle":
            st["phase_end"] = t + random.uniform(0.8, 1.8)
            st["dir_key"] = None
            st["opp_key"] = None
            st["press_period"] = random.uniform(0.25, 0.45)
            st["next_press"] = t + st["press_period"]
            return

        # Movement phase
        ensure_trot()
        # If we were moving before, schedule neutralization before starting new phase
        if schedule_neutralize(prev_phase):
            # store pending phase to start after neutralization completes
            st["pending_phase"] = phase
            st["pending_phase_end"] = t + (random.uniform(1.5, 4.0) if "turn" not in phase else random.uniform(1.0, 2.5))
            st["pending_dir_key"] = ACTION_KEYS[phase]
            st["pending_opp_key"] = OPP_KEY[phase]
            st["pending_press_period"] = random.uniform(0.25, 0.5)
            return

        # Otherwise, start immediately
        st["phase"] = phase
        st["phase_end"] = t + (random.uniform(1.5, 4.0) if "turn" not in phase else random.uniform(1.0, 2.5))
        st["dir_key"] = ACTION_KEYS[phase]
        st["opp_key"] = OPP_KEY[phase]
        st["press_period"] = random.uniform(0.25, 0.5)
        st["next_press"] = t  # press immediately

    # Start a phase if needed or if forced to stop
    if (st["phase"] is None) or (t >= st["phase_end"]) or _forced_stop:
        start_new_phase()

    # Neutralization sub-phase (before starting a new movement)
    if st["neutralizing"] and t >= st["neutral_next_press"]:
        env._key_callback(st["neutral_key"])  # press opposite to cancel
        st["neutral_presses_left"] -= 1
        st["neutral_next_press"] = t + (st["press_period"] * 0.8)
        if st["neutral_presses_left"] <= 0:
            st["neutralizing"] = False
            # If a movement is pending, start it now
            if st["pending_phase"] is not None:
                st["phase"] = st["pending_phase"]
                st["phase_end"] = st["pending_phase_end"]
                st["dir_key"] = st["pending_dir_key"]
                st["opp_key"] = st["pending_opp_key"]
                st["press_period"] = st["pending_press_period"]
                st["next_press"] = t
                st["pending_phase"] = None
    
    # Execute within the current phase
    if st["phase"] == "idle":
        # Nothing to do besides waiting.
        return env.target_base_vel()

    # Movement phase: issue periodic presses
    if t >= st["next_press"]:
        # Decide to accel, brake, or do nothing
        accel_p = 0.6
        brake_p = 0.2
        rnd = random.random()
        if rnd < accel_p:
            env._key_callback(st["dir_key"])  # accelerate
            st["press_count"] = min(st["press_count"] + 1, 6)
        elif rnd < accel_p + brake_p and st["press_count"] > 0:
            env._key_callback(st["opp_key"])  # small brake
            st["press_count"] = max(st["press_count"] - 1, 0)
        # else: do nothing this tick

        # Schedule next press with small jitter
        st["next_press"] = t + st["press_period"] * random.uniform(0.9, 1.2)

    return env.target_base_vel()


sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if __name__ == "__main__":
    
    # Now absolute imports will work
    from quadruped_pympc import config as cfg

    qpympc_cfg = cfg

    # Run the simulation with the desired configuration.....
    #run_simulation(qpympc_cfg=qpympc_cfg)

    # import learning.ml_test_walkability as ml_test_walkability
    import learning.ml_LSTM_walkability as ml_LSTM_walkability
    import learning.ml_MLP_walkability as ml_MLP_walkability

    #ml_LSTM_walkability.main()
    #ml_MLP_walkability.main()

    # run_simulation(qpympc_cfg=qpympc_cfg, num_episodes=1)
    run_simulation(qpympc_cfg=qpympc_cfg, num_episodes=1)
