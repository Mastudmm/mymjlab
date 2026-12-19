"""Task registration for the Go1 parkour vision task."""

from mjlab.tasks.parkour_vision.rl.actor import LEGACY_PARKOUR_TASK
from mjlab.tasks.parkour_vision.rl.runner import (
  ParkourAmpOnPolicyRunner,
  ParkourOnPolicyRunner,
)
from mjlab.tasks.parkour_vision.rl.v25_runner import ParkourV25AmpOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import unitree_go1_parkour_env_cfg
from .rl_cfg import (
  unitree_go1_parkour_amp_runner_cfg,
  unitree_go1_parkour_grouped_amp_runner_cfg,
  unitree_go1_parkour_legacy_runner_cfg,
  unitree_go1_parkour_runner_cfg,
)
from .v25_cfg import (
  V25_FLAT_TASK,
  V25_PARKOUR_TASK,
  V25D_FLAT_TASK,
  V25D_PARKOUR_TASK,
  V26_FLAT_TASK,
  V26_PARKOUR_TASK,
  unitree_go1_parkour_v25_env_cfg,
  unitree_go1_parkour_v25_runner_cfg,
  v25d_env_cfg,
  v25d_runner_cfg,
  v26_env_cfg,
  v26_runner_cfg,
)
from .v27a_cfg import V27A_FLAT_TASK, V27A_PARKOUR_TASK, v27a_env_cfg, v27a_runner_cfg
from .v27b_cfg import V27B_FLAT_TASK, V27B_PARKOUR_TASK, v27b_env_cfg, v27b_runner_cfg

# Parkour-terrain variant: straight-line obstacle courses (step stones /
# platforms / gaps) with milestone reward points, depth camera, and a pure
# forward (x-only) command.
register_mjlab_task(
  task_id="Mjlab-ParkourVision-Unitree-Go1",
  env_cfg=unitree_go1_parkour_env_cfg(),
  play_env_cfg=unitree_go1_parkour_env_cfg(play=True),
  rl_cfg=unitree_go1_parkour_runner_cfg(),
  runner_cls=ParkourOnPolicyRunner,
)

# AMP 变体（用户决定 2026-10-30）：env cfg 与原任务完全共享（AMP 不需要
# 任何环境侧观测/奖励项，判别器奖励在 runner 层混合），仅换 AMP runner
# 与 AMP 训练配置。原任务保留作 A/B 对照。
# 注意：AMP 变体从零训练——旧纯 PPO checkpoint 缺判别器状态且 optimizer
# 参数组不同，直接 resume 会 KeyError。
register_mjlab_task(
  task_id="Mjlab-ParkourVisionAMP-Unitree-Go1",
  env_cfg=unitree_go1_parkour_env_cfg(),
  play_env_cfg=unitree_go1_parkour_env_cfg(play=True),
  rl_cfg=unitree_go1_parkour_amp_runner_cfg(),
  runner_cls=ParkourAmpOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-ParkourVisionAMP-GroupedPPO-Unitree-Go1",
  env_cfg=unitree_go1_parkour_env_cfg(),
  play_env_cfg=unitree_go1_parkour_env_cfg(play=True),
  rl_cfg=unitree_go1_parkour_grouped_amp_runner_cfg(),
  runner_cls=ParkourAmpOnPolicyRunner,
)

register_mjlab_task(
  task_id=LEGACY_PARKOUR_TASK,
  env_cfg=unitree_go1_parkour_env_cfg(),
  play_env_cfg=unitree_go1_parkour_env_cfg(play=True),
  rl_cfg=unitree_go1_parkour_legacy_runner_cfg(),
  runner_cls=ParkourOnPolicyRunner,
)

for task_id, flat in ((V25_FLAT_TASK, True), (V25_PARKOUR_TASK, False)):
  register_mjlab_task(
    task_id=task_id,
    env_cfg=unitree_go1_parkour_v25_env_cfg(flat=flat),
    play_env_cfg=unitree_go1_parkour_v25_env_cfg(flat=flat, play=True),
    rl_cfg=unitree_go1_parkour_v25_runner_cfg(flat=flat),
    runner_cls=ParkourV25AmpOnPolicyRunner,
  )

for task_id, flat in ((V25D_FLAT_TASK, True), (V25D_PARKOUR_TASK, False)):
  register_mjlab_task(
    task_id=task_id,
    env_cfg=v25d_env_cfg(flat=flat),
    play_env_cfg=v25d_env_cfg(flat=flat, play=True),
    rl_cfg=v25d_runner_cfg(flat=flat),
    runner_cls=ParkourV25AmpOnPolicyRunner,
  )

for task_id, flat in ((V26_FLAT_TASK, True), (V26_PARKOUR_TASK, False)):
  register_mjlab_task(
    task_id=task_id,
    env_cfg=v26_env_cfg(flat=flat),
    play_env_cfg=v26_env_cfg(flat=flat, play=True),
    rl_cfg=v26_runner_cfg(flat=flat),
    runner_cls=ParkourV25AmpOnPolicyRunner,
  )

for task_id, flat in ((V27A_FLAT_TASK, True), (V27A_PARKOUR_TASK, False)):
  register_mjlab_task(
    task_id=task_id,
    env_cfg=v27a_env_cfg(flat=flat),
    play_env_cfg=v27a_env_cfg(flat=flat, play=True),
    rl_cfg=v27a_runner_cfg(flat=flat),
    runner_cls=ParkourV25AmpOnPolicyRunner,
  )

for task_id, flat in ((V27B_FLAT_TASK, True), (V27B_PARKOUR_TASK, False)):
  register_mjlab_task(
    task_id=task_id,
    env_cfg=v27b_env_cfg(flat=flat),
    play_env_cfg=v27b_env_cfg(flat=flat, play=True),
    rl_cfg=v27b_runner_cfg(flat=flat),
    runner_cls=ParkourV25AmpOnPolicyRunner,
  )
