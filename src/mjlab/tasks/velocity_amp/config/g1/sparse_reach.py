"""Flat-terrain G1 task for tracking a commanded left-palm offset."""

import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.observations import generated_commands
from mjlab.envs.mdp.rewards import action_rate_l2
from mjlab.managers import (
  CommandTerm,
  CommandTermCfg,
  EventTermCfg,
  MetricsTermCfg,
  ObservationGroupCfg,
  ObservationTermCfg,
  RewardTermCfg,
  SceneEntityCfg,
)
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat

from .env_cfgs import unitree_g1_flat_env_cfg
from .reach_expert import ResetFromG1Expert

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


class PalmTarget(CommandTerm):
  cfg: "PalmTargetCfg"

  def __init__(self, cfg: "PalmTargetCfg", env: "ManagerBasedRlEnv"):
    super().__init__(cfg, env)
    self.robot = env.scene["robot"]
    (self.palm_id,), _ = self.robot.find_sites("left_palm")
    self.target_w = torch.zeros(self.num_envs, 3, device=self.device)
    self.desired_palm_to_target_b = torch.zeros_like(self.target_w)
    self.command_std_m = self.target_w.new_tensor(cfg.command_std_m)
    if any(not math.isfinite(std) or std < 0.0 for std in cfg.command_std_m):
      raise ValueError(
        "Palm command standard deviations must be finite and nonnegative."
      )
    if not math.isfinite(cfg.tracking_scale_m) or cfg.tracking_scale_m <= 0.0:
      raise ValueError("Palm tracking reward scale must be finite and positive.")
    self.next_sample_step = torch.zeros_like(self.command_counter)
    low, high = cfg.resampling_time_range
    if not (math.isfinite(low) and math.isfinite(high) and 0.0 < low <= high):
      raise ValueError("Palm target resampling requires positive, ordered times.")
    self.min_period_steps = max(1, math.ceil(low / env.step_dt - 1e-9))
    self.max_period_steps = math.floor(high / env.step_dt + 1e-9)
    if self.min_period_steps > self.max_period_steps:
      raise ValueError("Palm target resampling range must contain a control step.")

  @property
  def command(self) -> torch.Tensor:
    """Desired vector from the palm to the ball in the pelvis frame."""
    return self.desired_palm_to_target_b

  @property
  def palm_to_target_w(self) -> torch.Tensor:
    return self.target_w - self.robot.data.site_pos_w[:, self.palm_id]

  @property
  def palm_to_target_b(self) -> torch.Tensor:
    return quat_apply_inverse(self.robot.data.root_link_quat_w, self.palm_to_target_w)

  @property
  def tracking_error_m(self) -> torch.Tensor:
    return torch.linalg.vector_norm(self.palm_to_target_b - self.command, dim=-1)

  def compute(self, dt: float) -> None:
    # The absolute control step also works for environments reset during this step.
    step = self._env.common_step_counter
    self.time_left[:] = (self.next_sample_step - step) * dt
    self._resample((self.next_sample_step <= step).nonzero().flatten())

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    # Generalized positions already contain the new expert state during reset.
    data = self.robot.data
    root_pose = data.data.qpos[env_ids[:, None], data.indexing.free_joint_q_adr]
    offset = torch.zeros(len(env_ids), 3, device=self.device)
    offset[:, 0].uniform_(*self.cfg.forward_range_m)
    offset[:, 1].uniform_(*self.cfg.left_range_m)
    target = root_pose[:, :3] + quat_apply(yaw_quat(root_pose[:, 3:7]), offset)
    # Use height above the floor even when the pelvis is near the ground.
    target[:, 2] = self._env.scene.env_origins[env_ids, 2]
    target[:, 2] += torch.empty_like(target[:, 2]).uniform_(*self.cfg.height_range_m)
    self.target_w[env_ids] = target
    self.desired_palm_to_target_b[env_ids] = (
      torch.randn_like(target) * self.command_std_m
    )

    # CommandTerm samples each duration. Round it onto the control clock so
    # each environment keeps the new ball and command for the full interval.
    dt = self._env.step_dt
    period_steps = (self.time_left[env_ids] / dt).round().long()
    period_steps.clamp_(self.min_period_steps, self.max_period_steps)
    self.time_left[env_ids] = period_steps * dt
    self.next_sample_step[env_ids] = self._env.common_step_counter + period_steps

  def _update_command(self) -> None:
    pass

  def _update_metrics(self) -> None:
    pass

  def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
    for env_idx in visualizer.get_env_indices(self.num_envs):
      ball = self.target_w[env_idx]
      desired_palm = ball - quat_apply(
        self.robot.data.root_link_quat_w[env_idx], self.command[env_idx]
      )
      visualizer.add_sphere(ball, 0.025, (0.15, 0.85, 0.25, 0.8), label="Target ball")
      visualizer.add_sphere(
        desired_palm,
        self.cfg.success_radius_m,
        (0.20, 0.50, 1.0, 0.45),
        label="Desired left palm",
      )


@dataclass(kw_only=True)
class PalmTargetCfg(CommandTermCfg):
  resampling_time_range: tuple[float, float] = (3.0, 10.0)
  forward_range_m: tuple[float, float] = (0.25, 0.55)
  left_range_m: tuple[float, float] = (0.12, 0.40)
  height_range_m: tuple[float, float] = (0.75, 1.10)
  command_std_m: tuple[float, float, float] = (0.08, 0.08, 0.08)
  tracking_scale_m: float = 0.20
  success_radius_m: float = 0.05

  def build(self, env: "ManagerBasedRlEnv") -> PalmTarget:
    return PalmTarget(self, env)


def _target(env: "ManagerBasedRlEnv") -> PalmTarget:
  term = env.command_manager.get_term("palm_target")
  assert isinstance(term, PalmTarget)
  return term


def palm_to_target_b(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """Return the current palm-to-target displacement in the pelvis frame."""
  return _target(env).palm_to_target_b


def palm_target_distance(env: "ManagerBasedRlEnv") -> torch.Tensor:
  return torch.linalg.vector_norm(_target(env).palm_to_target_w, dim=-1)


def palm_tracking_error(env: "ManagerBasedRlEnv") -> torch.Tensor:
  return _target(env).tracking_error_m


def palm_tracking_reward(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """Reward matching the desired pelvis-frame displacement at every step."""
  target = _target(env)
  scaled_error = target.tracking_error_m / target.cfg.tracking_scale_m
  return (1.0 + scaled_error.square()).reciprocal()


def palm_tracking_hit(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """Report the fraction of steps within tolerance of the commanded position."""
  target = _target(env)
  error = target.tracking_error_m
  return (error <= target.cfg.success_radius_m).to(error.dtype)


def _torso_up_alignment(
  env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  robot = env.scene[asset_cfg.name]
  torso_quat = robot.data.body_link_quat_w[:, asset_cfg.body_ids].squeeze(1)
  gravity_in_torso = quat_apply_inverse(torso_quat, robot.data.gravity_vec_w)
  return (-gravity_in_torso[:, 2]).clamp(-1.0, 1.0)


def torso_upright_reward(
  env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg, std: float
) -> torch.Tensor:
  """Reward upward torso alignment, including the sign of its vertical axis."""
  alignment = _torso_up_alignment(env, asset_cfg)
  tilt_error = 2.0 * (1.0 - alignment)
  return torch.exp(-tilt_error / std**2)


def torso_upright_fraction(
  env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg, max_tilt_deg: float
) -> torch.Tensor:
  alignment = _torso_up_alignment(env, asset_cfg)
  return (alignment >= math.cos(math.radians(max_tilt_deg))).float()


def contact_foot_slip(
  env: "ManagerBasedRlEnv", sensor_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """Penalize horizontal foot speed only while that foot touches the ground."""
  contacts = env.scene[sensor_name].data.found
  assert contacts is not None
  robot = env.scene[asset_cfg.name]
  foot_velocity_xy = robot.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
  return (foot_velocity_xy.square().sum(dim=-1) * (contacts > 0)).sum(dim=-1)


def pelvis_height_m(env: "ManagerBasedRlEnv") -> torch.Tensor:
  return env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]


def unitree_g1_sparse_reach_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_flat_env_cfg(play=play)
  cfg.episode_length_s = 20.0
  cfg.commands = {"palm_target": PalmTargetCfg(debug_vis=play)}
  for group_name in ("actor", "critic"):
    del cfg.observations[group_name].terms["command"]
  # Append the current measurement and command without adding observation lag.
  cfg.observations["palm_goal"] = ObservationGroupCfg(
    terms={
      "palm_to_target_b": ObservationTermCfg(func=palm_to_target_b),
      "desired_palm_to_target_b": ObservationTermCfg(
        func=generated_commands, params={"command_name": "palm_target"}
      ),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )

  for event_name in (
    "reset_base",
    "reset_robot_joints",
    "push_robot",
    "randomize_terrain",
  ):
    cfg.events.pop(event_name, None)
  cfg.events["reset_from_expert"] = EventTermCfg(
    func=ResetFromG1Expert,
    mode="reset",
    params={
      "motion_file": os.environ.get(
        "MJLAB_G1_REACH_MOTIONS", "dataset/g1_lafan_reach.npz"
      ),
    },
  )
  cfg.scene.sensors = tuple(
    sensor for sensor in cfg.scene.sensors or () if sensor.name != "ray_base"
  )
  cfg.terminations.pop("fell_over")
  cfg.curriculum.clear()
  # The palm term pays up to 1.0 per step. The upright term pays up to 0.1.
  cfg.rewards = {
    "palm_reach": RewardTermCfg(
      func=palm_tracking_reward, weight=1.0 / (cfg.sim.mujoco.timestep * cfg.decimation)
    ),
    "upright": RewardTermCfg(
      func=torso_upright_reward,
      weight=5.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
        "std": math.sqrt(0.2),
      },
    ),
    "foot_slip": RewardTermCfg(
      func=contact_foot_slip,
      weight=-0.25,
      params={
        "sensor_name": "feet_ground_contact",
        "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
      },
    ),
    # The unnormalized cost sums action changes across all 29 joints.
    "action_rate_l2": RewardTermCfg(func=action_rate_l2, weight=-0.05),
  }
  cfg.metrics.update(
    palm_distance_m=MetricsTermCfg(func=palm_target_distance),
    palm_tracking_error_m=MetricsTermCfg(func=palm_tracking_error),
    palm_hit_fraction=MetricsTermCfg(func=palm_tracking_hit),
    torso_upright_fraction=MetricsTermCfg(
      func=torso_upright_fraction,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
        "max_tilt_deg": 30.0,
      },
    ),
    pelvis_height_m=MetricsTermCfg(func=pelvis_height_m),
  )
  return cfg
