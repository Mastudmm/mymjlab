"""V27A adds privileged look-ahead geometry to the V26 critic only."""

from dataclasses import replace

import torch

from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.sensor import GridPatternCfg
from mjlab.terrains.terrain_generator import resolve_curriculum_column_names

from .v25_cfg import v26_env_cfg, v26_runner_cfg

V27A_FLAT_TASK = "Mjlab-ParkourVisionAMP-V27A-Flat-Unitree-Go1"
V27A_PARKOUR_TASK = "Mjlab-ParkourVisionAMP-V27A-Unitree-Go1"


def forward_profile(env, crawl_cols, bar_height):
  """Two yaw-aligned maps in metres: floor relative to trunk and overhead clearance.

  V26 crawl patches have a level floor at the patch origin. A downward ray
  hits the *top* of a bar. Subtract its configured thickness vertically to
  recover the underside and keep the floor underneath traversable.
  """
  scan = env.scene["critic_forward"].data
  z = scan.hit_pos_w[..., 2]
  valid = scan.distances >= 0
  clearance = torch.zeros_like(z)  # zero denotes open sky
  if crawl_cols:
    terrain = env.scene.terrain
    crawl = torch.zeros_like(terrain.terrain_types, dtype=torch.bool)
    for col in crawl_cols:
      crawl |= terrain.terrain_types == col
    floor = terrain.env_origins[:, 2:3]
    underside = z - bar_height - floor
    bar = crawl[:, None] & valid & (underside > 0)
    clearance = torch.where(bar, underside, clearance)
    z = torch.where(bar, floor, z)
  # Distinguish misses from flat ground and bound the input near patch edges.
  ground = torch.where(valid, z - scan.pos_w[:, 2:3], -2.0).clamp(-2.0, 2.0)
  return torch.cat((ground, clearance), dim=1)


def v27a_env_cfg(*, flat: bool, play: bool = False):
  cfg = v26_env_cfg(flat=flat, play=play)
  # Keep identical critic width during warmup, parkour and checkpoint loading.
  base = next(s for s in cfg.scene.sensors if s.name == "terrain_scan")
  scan = replace(
    base,
    name="critic_forward",
    debug_vis=False,
    max_distance=4.0,
    pattern=GridPatternCfg(size=(2.0, 0.6), resolution=0.1, offset=(1.0, 0.0, 1.7)),
  )
  cfg.scene.sensors = (*cfg.scene.sensors, scan)
  cols = ()
  height = 0.0
  if not flat:
    gen = cfg.scene.terrain.terrain_generator
    names = resolve_curriculum_column_names(gen)
    cols = tuple(i for i, name in enumerate(names) if name == "crawl")
    height = gen.sub_terrains["crawl"].bar_height
  cfg.observations["critic"].terms["forward_profile"] = ObservationTermCfg(
    func=forward_profile, params={"crawl_cols": cols, "bar_height": height}
  )
  return cfg


def v27a_runner_cfg(*, flat: bool):
  cfg = v26_runner_cfg(flat=flat)
  cfg.experiment_name = "go1_parkour_vision_amp_v27a"
  cfg.run_name = "v27a_flat_warmup" if flat else "v27a_critic_forward"
  return cfg
