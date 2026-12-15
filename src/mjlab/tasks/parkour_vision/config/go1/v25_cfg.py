"""Two compatible Go1 tasks for the V25 flat-to-parkour experiment."""

from dataclasses import dataclass, fields, replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.parkour_vision.mdp import v25d_rewards, v26_rewards
from mjlab.tasks.parkour_vision.mdp.rewards import flat_collision_failure
from mjlab.tasks.parkour_vision.mdp.waypoint_command import WaypointVelocityCommandCfg
from mjlab.tasks.velocity_amp.config.go1.rl_cfg import RslRlAmpOnPolicyRunnerCfg
from mjlab.tasks.velocity_vision.config.go1.env_cfgs import unitree_go1_flat_env_cfg

from .env_cfgs import unitree_go1_parkour_env_cfg
from .rl_cfg import unitree_go1_parkour_amp_runner_cfg

V25_FLAT_TASK = "Mjlab-ParkourVisionAMP-V25-Flat-Unitree-Go1"
V25_PARKOUR_TASK = "Mjlab-ParkourVisionAMP-V25-Unitree-Go1"
V25D_PARKOUR_TASK = "Mjlab-ParkourVisionAMP-V25D-Unitree-Go1"
V25D_FLAT_TASK = "Mjlab-ParkourVisionAMP-V25D-Flat-Unitree-Go1"


@dataclass
class ParkourV25RunnerCfg(RslRlAmpOnPolicyRunnerCfg):
  flat_warmup_iterations: int = 200


def unitree_go1_parkour_v25_runner_cfg(*, flat: bool) -> ParkourV25RunnerCfg:
  base = unitree_go1_parkour_amp_runner_cfg()
  cfg = ParkourV25RunnerCfg(**{f.name: getattr(base, f.name) for f in fields(base)})
  cfg.experiment_name = "go1_parkour_vision_amp_v25"
  cfg.run_name = "v25_flat_warmup" if flat else "v25_parkour"
  cfg.logger = "tensorboard"
  cfg.max_iterations = cfg.flat_warmup_iterations if flat else 4800
  return cfg


def v25d_runner_cfg(*, flat: bool) -> ParkourV25RunnerCfg:
  cfg = unitree_go1_parkour_v25_runner_cfg(flat=flat)
  cfg.experiment_name = "go1_parkour_vision_amp_v25d"
  cfg.run_name = "v25d_flat_warmup" if flat else "v25d_tracking_no_bonus"
  return cfg


def v25d_env_cfg(*, flat: bool, play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go1_parkour_v25_env_cfg(flat=flat, play=play)
  if flat:
    return cfg
  # A zero weight skips the term entirely, breaking claimed-point curricula.
  cfg.rewards["reward_point_bonus"].params["bonus_value"] = 0.0
  cfg.rewards["track_linear_velocity"].func = v25d_rewards.RouteTracking
  cfg.rewards["track_linear_velocity"].params.update(distance=0.05, grace=0.8, fade=0.4)
  cfg.rewards["track_angular_velocity"].func = v25d_rewards.moving_yaw
  cfg.rewards["upright"].func = v25d_rewards.moving_upright
  cfg.rewards["pose"].func = v25d_rewards.MovingPose
  cfg.rewards["air_time"].func = v25d_rewards.moving_air_time
  if "command_vel" in cfg.curriculum:
    cfg.curriculum["command_vel"].params["unit_peak"] = True
  return cfg


def unitree_go1_parkour_v25_env_cfg(
  *, flat: bool, play: bool = False
) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go1_parkour_env_cfg(play=play)
  terrain = cfg.scene.terrain
  assert terrain is not None and terrain.terrain_generator is not None
  terrain.spawn_terrain_names = None
  terrain.spawn_terrain_probs = None

  if flat:
    normal_flat = unitree_go1_flat_env_cfg(play=play)
    terrain.terrain_type = "plane"
    terrain.terrain_generator = None
    cfg.curriculum.clear()
    cfg.commands["twist"] = normal_flat.commands["twist"]
    # Track the requested x/y velocities, including slow movement and braking.
    for name in ("track_linear_velocity", "track_angular_velocity"):
      cfg.rewards[name] = normal_flat.rewards[name]
    del cfg.rewards["reward_point_bonus"]
    cfg.rewards["flat_spawn_collision"] = RewardTermCfg(
      func=flat_collision_failure, weight=-25.0
    )
    for name in ("parkour_completed", "vel_violate", "out_of_bounds"):
      del cfg.terminations[name]
  else:
    generator = terrain.terrain_generator
    # Five curriculum columns allocate 2/5 to walls and 1/5 to each other type.
    # The terrain entity assigns equal numbers of environments to the columns.
    shares = {
      "platforms": 0.4,
      "crawl": 0.2,
      "pyramid_stairs": 0.2,
      "pyramid_stairs_inv": 0.2,
    }
    terrain.terrain_generator = replace(
      generator,
      sub_terrains={
        name: replace(generator.sub_terrains[name], proportion=share)
        for name, share in shares.items()
      },
    )
    command = cfg.commands["twist"]
    assert isinstance(command, WaypointVelocityCommandCfg)
    command.ranges.lin_vel_x = (0.2, command.ranges.lin_vel_x[1])
    command.rel_standing_envs = 0.0
    cfg.rewards["flat_spawn_collision"].weight = -25.0

  return cfg


V26_FLAT_TASK = "Mjlab-ParkourVisionAMP-V26-Flat-Unitree-Go1"
V26_PARKOUR_TASK = "Mjlab-ParkourVisionAMP-V26-Unitree-Go1"


def v26_runner_cfg(*, flat: bool) -> ParkourV25RunnerCfg:
  cfg = v25d_runner_cfg(flat=flat)
  cfg.experiment_name = "go1_parkour_vision_amp_v26"
  cfg.run_name = "v26_flat_warmup" if flat else "v26_crossings_pose"
  return cfg


def v26_env_cfg(*, flat: bool, play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = v25d_env_cfg(flat=flat, play=play)
  if flat:
    return cfg
  # Each row already samples its own difficulty. Remove the additional
  # independent +/-5 cm jitter that could invert adjacent wall heights.
  terrain = cfg.scene.terrain
  generator = terrain.terrain_generator
  parts = dict(generator.sub_terrains)
  parts["platforms"] = replace(parts["platforms"], height_jitter=0.0)
  terrain.terrain_generator = replace(generator, num_rows=20, sub_terrains=parts)
  if "terrain_levels" in cfg.curriculum:
    cfg.curriculum["terrain_levels"].params["obstacle_crossings"] = True
  cfg.rewards["upright"].func = v26_rewards.moving_upright
  cfg.rewards["pose"].func = v26_rewards.MovingPose
  return cfg
