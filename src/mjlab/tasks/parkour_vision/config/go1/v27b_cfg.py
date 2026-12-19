"""V27B uses the episode heading for stair rewards and difficulty."""

from .v27a_cfg import v27a_env_cfg, v27a_runner_cfg

V27B_FLAT_TASK = "Mjlab-ParkourVisionAMP-V27B-Flat-Unitree-Go1"
V27B_PARKOUR_TASK = "Mjlab-ParkourVisionAMP-V27B-Unitree-Go1"


def v27b_env_cfg(*, flat: bool, play: bool = False):
  cfg = v27a_env_cfg(flat=flat, play=play)
  if not flat:
    cfg.rewards["track_linear_velocity"].params["directional_stairs"] = True
    if "terrain_levels" in cfg.curriculum:
      cfg.curriculum["terrain_levels"].params["directional_stairs"] = True
  return cfg


def v27b_runner_cfg(*, flat: bool):
  cfg = v27a_runner_cfg(flat=flat)
  cfg.experiment_name = "go1_parkour_vision_amp_v27b"
  cfg.run_name = "v27b_flat_warmup" if flat else "v27b_directional_stairs"
  return cfg
