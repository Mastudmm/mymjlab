"""Waypoint-directed velocity command for the parkour task.

Extreme-Parkour-style adaptive command: instead of a fixed pure-x velocity,
the command is recomputed EVERY step to point at the next terrain reward
point. The body-frame linear velocity is the world-frame direction to the
waypoint rotated into the base frame and scaled by the (curriculum-controlled)
commanded speed; the yaw rate comes from a P controller on the heading error
toward the waypoint. Following the command therefore walks the robot through
the obstacle chain by construction.

Waypoint advancement per env (re-checked in a loop so skipped points collapse
in a single step):

- reached: xy distance < ``reach_radius`` AND base z above the point z +
  ``z_margin`` (same height gate as ``reward_point_bonus`` — a robot still on
  the ground in front of a wall does not switch to the far side);
- passed: base x beyond the point x + ``pass_margin`` (a target behind the
  robot can never be reached by moving forward);
- timed out: time spent on the current waypoint exceeds the effective budget

  ``max(waypoint_timeout, dist / speed * timeout_speed_factor)``

  The second term is the feasibility floor: a robot moving AT the commanded
  speed never times out (its arrival time times the factor stays below the
  budget), so shrinking ``waypoint_timeout`` through
  :func:`mjlab.tasks.parkour_vision.mdp.curriculums.waypoint_timeout_schedule`
  can never make the command infeasible — only slower-than-commanded motion
  (slow climbing, circling to farm the tracking reward) trips it.

The speed magnitude is sampled once per episode from ``ranges.lin_vel_x``
(the score curriculum raises its upper bound); the waypoint chain restarts
from the first reward point on every episode reset.

Two aiming modes (``chain_tail_goal``, added 2026-11-03):

- ``False`` (training default): the adaptive waypoint chain above — the
  command steps through the reward points of the env's terrain column.
- ``True`` (full-course play): the command ALWAYS aims at the LAST reward
  point of the chain, i.e. the finish of the whole straight-line course
  (crawl bars -> gap -> high platforms -> stairs). Used by
  ``--full-terrain`` so the commanded direction stays "toward the end of the
  last terrain" while the robot advances over each obstacle in turn; reward
  points keep paying their bonus, they are simply not used as intermediate
  command targets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.tasks.velocity_vision.mdp.velocity_command import (
  UniformVelocityCommandCfg,
)
from mjlab.terrains.terrain_generator import resolve_curriculum_column_names
from mjlab.utils.lab_api.math import quat_apply_inverse, wrap_to_pi

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


class WaypointVelocityCommand(CommandTerm):
  cfg: WaypointVelocityCommandCfg

  def __init__(self, cfg: WaypointVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)

    self.robot = env.scene[cfg.entity_name]

    terrain = getattr(env.scene, "terrain", None)
    points = None if terrain is None else terrain.reward_points
    if points is not None:
      self._max_points = int(points.shape[2])
      self._has_points = True
    else:
      self._max_points = 0
      self._has_points = False

    # -- Per-terrain command-mode dispatch (2026-11-01) --
    # Terrain columns listed in cfg.heading_terrain_names are POINT-LESS
    # terrains (e.g. the native stairs): the waypoint chain cannot exist
    # there, so those envs run mjlab's native heading mode instead (body-x
    # speed + P-controlled yaw toward a per-episode heading target). The
    # command buffer layout [vx, vy, wz] is IDENTICAL for both modes, so the
    # observation pipeline, tracking rewards and AMP are untouched.
    self._heading_cols: torch.Tensor | None = None
    if terrain is not None and self.cfg.heading_terrain_names:
      generator_cfg = terrain.cfg.terrain_generator
      if generator_cfg is not None and bool(
        getattr(generator_cfg, "curriculum", False)
      ):
        column_names = resolve_curriculum_column_names(generator_cfg)
        cols = [
          col
          for col, name in enumerate(column_names)
          if name in self.cfg.heading_terrain_names
        ]
        if cols:
          self._heading_cols = torch.tensor(cols, dtype=torch.long, device=self.device)
        else:
          # Tolerant fallback (backward compatibility): a terrain generator
          # without the named columns (e.g. the old platforms-only preset)
          # simply runs waypoint mode everywhere. Same convention as
          # UniformVelocityCommand's terrain_command_ranges warning.
          print(
            "[WaypointVelocityCommand] heading_terrain_names "
            f"{self.cfg.heading_terrain_names} match no column in the current "
            f"terrain grid (available: {column_names}); heading mode disabled."
          )

    # Body-frame command [vx, vy, wz], same layout as UniformVelocityCommand
    # so the observation pipeline (generated_commands) is unchanged.
    self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
    # Commanded speed magnitude, sampled once per episode from ranges.lin_vel_x
    # (waypoint envs) or cfg.heading_speed_range (heading envs).
    self.speed = torch.zeros(self.num_envs, device=self.device)
    # Per-env waypoint chain state (waypoint envs only; heading envs keep the
    # chain parked at index 0 where the advancement loop is a no-op).
    self.waypoint_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.waypoint_time = torch.zeros(self.num_envs, device=self.device)
    # World-frame heading target for heading-mode envs (sampled per episode).
    self.heading_target = torch.zeros(self.num_envs, device=self.device)
    self.is_standing_env = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )

    self.metrics["dist_to_waypoint"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["waypoint_progress"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def heading_direction_w(self) -> torch.Tensor:
    """Unit XY target sampled once per episode, independent of body yaw."""
    return torch.stack((self.heading_target.cos(), self.heading_target.sin()), dim=1)

  def _heading_mask(self) -> torch.Tensor:
    """Boolean mask [num_envs]: True on envs whose terrain column runs the
    heading command mode. Derived from terrain_types every call (cheap gather)
    so it stays correct even if the entity ever reassigns columns."""
    if self._heading_cols is None:
      return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    terrain = self._env.scene.terrain
    assert terrain is not None
    return torch.isin(terrain.terrain_types, self._heading_cols)

  @property
  def command(self) -> torch.Tensor:
    """Lazily (re)compute the direction command from the CURRENT base pose.

    Consumers (observations, rewards, terminations) may read the command at
    points where no ``compute()`` has run yet — notably right after
    ``env.reset()``, whose observations are taken before the first
    ``command_manager.compute()``. Derived pose quantities (``xpos``/
    ``xquat``) are stale inside the reset block (forward kinematics has not
    run yet), so the command MUST NOT be baked into a buffer during
    ``_resample_command``; recomputing at read time always sees a fresh pose
    (observations are computed after ``sim.forward()``). The math is a few
    elementwise ops per env, so recomputing on every access is cheap.
    """
    self._refresh_command_buffer()
    return self.vel_command_b

  def _refresh_command_buffer(self) -> None:
    if self._has_points:
      self._compute_direction_command()
    else:
      self.vel_command_b.zero_()
    # Standing envs get a zero command (highest priority).
    standing_env_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()
    self.vel_command_b[standing_env_ids, :] = 0.0

  def _update_metrics(self) -> None:
    if not self._has_points:
      return
    points, counts = self._waypoint_batch()
    batch = torch.arange(self.num_envs, device=self.device)
    idx = self._target_index((counts - 1).clamp(min=0))
    wp = points[batch, idx]
    base_pos = self.robot.data.root_link_pos_w
    dist = torch.norm(wp[:, :2] - base_pos[:, :2], dim=-1)
    self.metrics["dist_to_waypoint"] += dist * (counts > 0).float()

  def _target_index(self, idx_max: torch.Tensor) -> torch.Tensor:
    """Index of the reward point the command currently aims at.

    Waypoint mode steps through the chain via ``waypoint_idx``; the
    ``chain_tail_goal`` mode (full-course play) always aims at the LAST point
    (the course finish), so the commanded direction never switches between
    terrains. ``idx_max`` is the per-env last index (``counts - 1``, >= 0).
    """
    if self.cfg.chain_tail_goal:
      return idx_max
    return torch.minimum(self.waypoint_idx, idx_max)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    r = torch.empty(len(env_ids), device=self.device)
    # Speed magnitude: waypoint envs sample the (curriculum-controlled)
    # forward range; heading envs sample their own (static) range.
    heading = self._heading_mask()[env_ids]
    # Keep the first sample when the buffer is reused for the heading group.
    waypoint_speed = r.uniform_(*self.cfg.ranges.lin_vel_x).clone()
    heading_speed = r.uniform_(*self.cfg.heading_speed_range)
    self.speed[env_ids] = torch.where(heading, heading_speed, waypoint_speed)
    self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) < self.cfg.rel_standing_envs
    # Heading targets: sampled for every env but consumed only by heading
    # envs (waypoint envs aim at their waypoints instead).
    self.heading_target[env_ids] = r.uniform_(*self.cfg.heading_range)
    # resampling_time_range is (1e9, 1e9), so this only fires on episode
    # reset: restart the waypoint chain from the first reward point.
    # NOTE: do NOT touch the command buffer here — the base pose (xpos/xquat)
    # is stale inside the reset block; the command property recomputes lazily
    # from the fresh pose at read time (see the property docstring).
    self.waypoint_idx[env_ids] = 0
    self.waypoint_time[env_ids] = 0.0

  def _update_command(self) -> None:
    # Called from compute() after sim.forward(): base pose is fresh, so this
    # is where per-step waypoint advancement is evaluated.
    self.waypoint_time += self._env.step_dt
    if self._has_points:
      self._advance_waypoints()
    self._refresh_command_buffer()

  def _advance_waypoints(self) -> None:
    # Full-course goal mode has no intermediate command targets to advance
    # through (the command always aims at the chain tail), so the chain stays
    # parked at index 0 and every per-step advancement check is skipped.
    if self.cfg.chain_tail_goal:
      return
    points, counts = self._waypoint_batch()
    batch = torch.arange(self.num_envs, device=self.device)
    idx_max = (counts - 1).clamp(min=0)
    base_pos = self.robot.data.root_link_pos_w

    # -- Waypoint advancement: reached | passed | timed out. Loop so that a
    # robot beyond several points at once collapses them in one step.
    advanced = torch.zeros(self.num_envs, device=self.device)
    for _ in range(self._max_points):
      idx = torch.minimum(self.waypoint_idx, idx_max)
      wp = points[batch, idx]
      dist_xy = torch.norm(wp[:, :2] - base_pos[:, :2], dim=-1)
      reached = (dist_xy < self.cfg.reach_radius) & (
        base_pos[:, 2] > wp[:, 2] + self.cfg.z_margin
      )
      passed = base_pos[:, 0] > wp[:, 0] + self.cfg.pass_margin
      timeout = self.waypoint_time > self._effective_timeout(dist_xy)
      advance = (reached | passed | timeout) & (self.waypoint_idx < idx_max)
      if not bool(advance.any()):
        break
      self.waypoint_idx = torch.where(advance, self.waypoint_idx + 1, self.waypoint_idx)
      self.waypoint_time = torch.where(advance, 0.0, self.waypoint_time)
      advanced += advance.float()
    self.metrics["waypoint_progress"] += advanced

  def _compute_direction_command(self) -> None:
    """Fill ``vel_command_b`` from the current pose and waypoint state."""
    points, counts = self._waypoint_batch()
    batch = torch.arange(self.num_envs, device=self.device)
    idx_max = (counts - 1).clamp(min=0)
    base_pos = self.robot.data.root_link_pos_w

    idx = self._target_index(idx_max)
    wp = points[batch, idx]
    delta = wp[:, :2] - base_pos[:, :2]
    dist_xy = torch.norm(delta, dim=-1)
    dir_w = delta / dist_xy.clamp(min=1e-6).unsqueeze(-1)

    # Exhausted-chain override (user fix 2026-10-31): once the LAST waypoint
    # is behind the robot, pointing the command back at it creates a limit
    # cycle around the finish point (the direction flips each time the robot
    # crosses the point), so a slow policy never crosses the success line
    # (last_point + margin) and idles there forever in play (infinite episode
    # length). Freeze the direction to the chain axis (+x) instead, so the
    # robot keeps walking forward and parkour_completed fires. Measured
    # before the fix (AMP lerp=0.8 checkpoint, 2500 play steps): 4/4 envs
    # spent ~2000 steps circling the finish with ZERO resets.
    # ``idx >= idx_max`` covers both modes: the normal chain only reaches the
    # tail index once exhausted, while ``chain_tail_goal`` mode aims at the
    # tail from step 0 (idx == idx_max) — the +x freeze therefore applies as
    # soon as the robot is past the course finish in THAT mode too.
    exhausted = (idx >= idx_max) & (base_pos[:, 0] > wp[:, 0])
    if bool(exhausted.any()):
      forward = torch.zeros_like(dir_w)
      forward[:, 0] = 1.0
      dir_w = torch.where(exhausted.unsqueeze(-1), forward, dir_w)

    # Yaw rate: P controller on the heading error toward the waypoint
    # (same pattern as UniformVelocityCommand's heading_command mode).
    target_heading = torch.atan2(dir_w[:, 1], dir_w[:, 0])
    heading_err = wrap_to_pi(target_heading - self.robot.data.heading_w)
    wz = torch.clip(
      self.cfg.heading_control_stiffness * heading_err,
      min=self.cfg.ranges.ang_vel_z[0],
      max=self.cfg.ranges.ang_vel_z[1],
    )

    # Body-frame linear velocity: world direction rotated into the base
    # frame, scaled by the commanded speed.
    dir3_w = torch.cat(
      [dir_w, torch.zeros(self.num_envs, 1, device=self.device)], dim=-1
    )
    dir_b = quat_apply_inverse(self.robot.data.root_link_quat_w, dir3_w)
    self.vel_command_b[:, :2] = dir_b[:, :2] * self.speed.unsqueeze(-1)
    self.vel_command_b[:, 2] = wz

    # -- Heading-mode override (point-less terrain columns, e.g. stairs) --
    # mjlab's native heading command semantics (UniformVelocityCommand):
    # body-x speed from the static per-terrain range, zero lateral speed,
    # yaw rate from a P controller on the heading error toward the sampled
    # world-frame target. The waypoint math above computed garbage for these
    # envs (their waypoint slot is the unfilled (0,0,0) array position), so
    # this override REPLACES their whole command.
    heading = self._heading_mask()
    if bool(heading.any()):
      heading_err = wrap_to_pi(self.heading_target - self.robot.data.heading_w)
      wz_heading = torch.clip(
        self.cfg.heading_control_stiffness * heading_err,
        min=self.cfg.ranges.ang_vel_z[0],
        max=self.cfg.ranges.ang_vel_z[1],
      )
      self.vel_command_b[heading, 0] = self.speed[heading]
      self.vel_command_b[heading, 1] = 0.0
      self.vel_command_b[heading, 2] = wz_heading[heading]

    # Envs without reward points that are NOT in heading mode get no command
    # (historical behavior for point-less terrains).
    self.vel_command_b[(counts == 0) & ~heading] = 0.0

  def _effective_timeout(self, dist_xy: torch.Tensor) -> torch.Tensor:
    """Effective per-waypoint time budget (seconds).

    ``max(waypoint_timeout, dist / speed * timeout_speed_factor)``: the second
    term guarantees the budget always exceeds the commanded-speed arrival time
    by the safety factor, so the curriculum can shorten ``waypoint_timeout``
    without ever making the command infeasible.
    """
    feasible = dist_xy / self.speed.clamp(min=0.1) * self.cfg.timeout_speed_factor
    return torch.maximum(feasible, torch.full_like(feasible, self.cfg.waypoint_timeout))

  def _waypoint_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-env reward points [B, max, 3] and counts [B] (world frame)."""
    terrain = self._env.scene.terrain
    assert terrain is not None
    points_t = terrain.reward_points
    counts_t = terrain.reward_counts
    assert points_t is not None and counts_t is not None, (
      "WaypointVelocityCommand requires terrain with reward points."
    )
    return points_t[terrain.terrain_levels, terrain.terrain_types], counts_t[
      terrain.terrain_levels, terrain.terrain_types
    ]

  # Visualization.

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    """Draw the active waypoint (red sphere) and the command ray to it."""
    if not self._has_points:
      return
    terrain = self._env.scene.terrain
    assert terrain is not None
    points_t = terrain.reward_points
    counts_t = terrain.reward_counts
    assert points_t is not None and counts_t is not None
    base_pos_ws = self.robot.data.root_link_pos_w

    for batch in visualizer.get_env_indices(self.num_envs):
      row = int(terrain.terrain_levels[batch].item())
      col = int(terrain.terrain_types[batch].item())
      count = int(counts_t[row, col].item())
      base = base_pos_ws[batch].detach().cpu().numpy()
      if count == 0:
        # Heading-mode columns: draw the commanded heading direction (green
        # ray) instead of a waypoint sphere.
        if bool(self._heading_mask()[batch].item()):
          yaw = float(self.heading_target[batch].item())
          target = base + 0.6 * np.array([np.cos(yaw), np.sin(yaw), 0.0])
          visualizer.add_arrow(
            base + np.array([0.0, 0.0, 0.1]),
            target + np.array([0.0, 0.0, 0.1]),
            color=(0.2, 0.8, 0.3, 0.7),
            width=0.02,
          )
        continue
      # chain_tail_goal mode parks the chain at index 0, so the drawn target
      # must be the same tail the command actually aims at.
      if self.cfg.chain_tail_goal:
        idx = count - 1
      else:
        idx = min(int(self.waypoint_idx[batch].item()), count - 1)
      wp = points_t[row, col, idx].detach().cpu().numpy()
      visualizer.add_sphere(wp, 0.12, (0.9, 0.25, 0.25, 0.9))
      visualizer.add_arrow(
        base + np.array([0.0, 0.0, 0.1]),
        wp + np.array([0.0, 0.0, 0.1]),
        color=(0.9, 0.25, 0.25, 0.6),
        width=0.02,
      )


@dataclass(kw_only=True)
class WaypointVelocityCommandCfg(CommandTermCfg):
  entity_name: str
  ranges: UniformVelocityCommandCfg.Ranges
  # Waypoint chain state must survive within an episode; the magnitude is
  # only resampled on episode reset, hence the near-infinite interval.
  resampling_time_range: tuple[float, float] = (1e9, 1e9)
  heading_control_stiffness: float = 1.5
  reach_radius: float = 0.3
  z_margin: float = 0.05
  pass_margin: float = 0.2
  # Base per-waypoint time budget (s); shrunk by the timeout curriculum as
  # the reward-point pass rate improves.
  waypoint_timeout: float = 10.0
  timeout_speed_factor: float = 1.3
  rel_standing_envs: float = 0.05
  # -- Per-terrain heading-mode dispatch (2026-11-01) --
  # Sub-terrain names (keys of terrain_generator.sub_terrains) whose columns
  # run mjlab's native heading command instead of the waypoint chain. These
  # should be POINT-LESS terrains (no reward points), e.g. the native stairs.
  heading_terrain_names: tuple[str, ...] = ()
  # Speed magnitude range sampled per episode for heading-mode envs (static —
  # deliberately NOT coupled to the waypoint speed curriculum).
  heading_speed_range: tuple[float, float] = (0.2, 0.5)
  # World-frame heading target sampling range for heading-mode envs. Full
  # (−π, +π] = omnidirectional (mjlab native default, user decision
  # 2026-11-01); use a narrower forward-biased range to keep robots roughly
  # along the patch axis.
  heading_range: tuple[float, float] = (-math.pi, math.pi)
  # -- Full-course goal mode (2026-11-03, --full-terrain play) --
  # When True the command ALWAYS aims at the LAST reward point of the env's
  # chain (the finish of the whole straight-line course) instead of stepping
  # through intermediate waypoints; reward points still pay their bonus.
  # Training keeps this False (adaptive waypoint chain).
  chain_tail_goal: bool = False

  def __post_init__(self):
    if self.reach_radius <= 0.0:
      raise ValueError("reach_radius must be positive.")
    if self.timeout_speed_factor <= 1.0:
      raise ValueError(
        "timeout_speed_factor must exceed 1.0 so the effective timeout stays "
        "slightly longer than the commanded-speed arrival time."
      )
    if self.ranges.ang_vel_z[0] >= self.ranges.ang_vel_z[1]:
      raise ValueError("ranges.ang_vel_z must be an increasing pair.")
    if self.heading_speed_range[0] > self.heading_speed_range[1]:
      raise ValueError("heading_speed_range must be an increasing pair.")
    if self.heading_range[0] >= self.heading_range[1]:
      raise ValueError("heading_range must be an increasing pair.")

  def build(self, env: ManagerBasedRlEnv) -> WaypointVelocityCommand:
    return WaypointVelocityCommand(self, env)
