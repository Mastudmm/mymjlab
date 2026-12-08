"""Parkour vision env cfg (robot-agnostic task layer).

本文件是 parkour 任务的**唯一**任务层配置入口，原则：**一个文件看全**。
奖励表 / 终止表 / 课程表 / 命令 / 深度观测 / 出生与相机事件 全部在此显式
写出（func + weight + params 一体），不做"改一个 weight"式的局部覆盖——
任何旋钮都应该在这一个文件里可见、可改。

仍在别处的配置（有意保留，勿在此重复）：
- PPO/网络超参（lr、gamma、entropy、depth_shape）:
    config/go1/rl_cfg.py
- 机器人本体、传感器、domain randomization、Go1 姿态 std:
    velocity_vision/config/go1/env_cfgs.py（机器人相关层）
- 控制频率与回合长度在此文件 misc 段显式写出（与 base 相同值）。
- 墙体几何（墙高阶梯/厚度/间距）: terrains/config.py 的
    PARKOUR_TERRAINS_CFG（2026-10-27 已全部显式暴露）。

继承结构：velocity_vision/velocity_env_cfg.py（骨架）
  -> velocity_vision/config/go1/env_cfgs.py（Go1 特化）
  -> 本文件 apply_parkour_overrides（最后执行，优先级最高）
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.parkour_vision import mdp
from mjlab.tasks.velocity_vision import mdp as vv_mdp
from mjlab.tasks.velocity_vision.mdp import UniformVelocityCommandCfg
from mjlab.terrains.config import FULL_PARKOUR_TERRAINS_CFG, PARKOUR_TERRAINS_CFG
from mjlab.utils.noise import UniformNoiseCfg as Unoise


# ---- 公共 SceneEntityCfg 工厂（每个 term 必须拿独立实例）----
# 为什么用工厂而不是共享常量：SceneEntityCfg.resolve() 会把解析出的 ids 写回
# 自身（如 site_ids=[2,3,4,5]）。共享实例被第一个 term resolve 后，第二个
# term 再 resolve 同一实例会走 names+ids 一致性校验，而校验里
# computed_names(list) != names(tuple) 是纯类型比较（_normalize_to_list 不
# 转换 tuple），必然 ValueError（2026-10-27 实证）。工厂保证实例唯一。
def _robot():
  return SceneEntityCfg("robot")


def _trunk():
  return SceneEntityCfg("robot", body_names=("trunk",))


def _all_joints():
  return SceneEntityCfg("robot", joint_names=(".*",))


def _feet_sites():
  return SceneEntityCfg("robot", site_names=("FR", "FL", "RR", "RL"))


def _front_feet():
  return SceneEntityCfg("robot", site_names=("FR", "FL"))


def _gait_sites():
  # gait_force 两项的足部顺序与上面不同（历史约定）：对角/相邻配对按此顺序。
  return SceneEntityCfg("robot", site_names=("FL", "FR", "RL", "RR"))


def apply_parkour_overrides(
  cfg: ManagerBasedRlEnvCfg,
  terrain_cfg=PARKOUR_TERRAINS_CFG,
  play: bool = False,
) -> None:
  """在 velocity_vision env cfg 上叠加 parkour 任务层配置。

  整表替换 rewards/terminations/curriculum：本函数执行后，这三个表的内容
  **完全**由本文件决定，继承层不再有任何隐式残留项。
  """
  # ============================================================
  # 0. 地形与全局开关
  # ============================================================
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = replace(terrain_cfg)
  # 所有 env 从 row 0（墙高 ~0 m）起步，难度由课程按奖励点通过率推进。
  cfg.scene.terrain.max_init_terrain_level = 0
  # 出生占比（用户定版 2026-11-04，取代 2026-11-03 的五列加权 30/20/20/15/15）：
  # 训练只在 platforms（75%）与 crawl（25%）上出生；platform_gap 与两列
  # 原生台阶**仍在网格里生成**（地形还在，奖励点/heading 列配置不变，TB
  # 列名照旧），但不在出生过滤名单里 => 训练中没有任何 env 会在那里出生。
  # 网格布局保持 5 列等比（proportion 机制在 curriculum 网格下会挤占列，
  # 2026-11-03 实证），占比只通过出生加权表达；概率由 _resolve_spawn_probs
  # 按「名字->列」映射（书写顺序不再影响结果），multinomial 采样。
  # 注意：列在构造时定死后终身不变（课程只升降行），所以这个初始占比就是
  # 训练全程的占比。full-terrain play 会在自己 override 里覆盖本字段（单列
  # 名单 + 清概率，长度不一致会触发 1:1 校验）。
  # play/eval（五列模式）保持均匀覆盖所有列（评估不偏科，沿用 2026-11-03 语义）。
  if play:
    cfg.scene.terrain.spawn_terrain_names = tuple(terrain_cfg.sub_terrains.keys())
    cfg.scene.terrain.spawn_terrain_probs = None
  else:
    cfg.scene.terrain.spawn_terrain_names = ("platforms", "crawl")
    cfg.scene.terrain.spawn_terrain_probs = (0.75, 0.25)

  # 控制频率 / 回合（与 base 相同，显式写出便于调整）。
  cfg.decimation = 4  # 50 Hz 控制（200 Hz 物理 / 4）
  cfg.episode_length_s = 20.0
  # 每步总奖励截零（EP only_positive_rewards）。2026-10-21 实证对本任务
  # 反效果（惩罚项压过正项时梯度全无 -> std 爆炸死锁），保持关闭。
  cfg.only_positive_rewards = False
  cfg.scale_rewards_by_dt = True

  # ============================================================
  # 1. 奖励表（整表替换，29 项全部显式）
  # ------------------------------------------------------------
  # 预算设计（2026-10-25 再平衡，rate/s @20s 回合）：
  #   站立 ≈ +0.49/s（10 分） << 行走 ≈ +1.3/s（26 分） << 通关 ≈ 66 分
  # 姿态类正奖励只是"稳定器"，主力是 tracking（稠密）+ 奖励点（稀疏）。
  # ============================================================
  cfg.rewards = {
    # ---- 主任务驱动 ----
    # 线性截断方向跟踪（EP 同款）：r = min(<v_xy_w, d_cmd_w>, v_cmd)，
    # 误差大时仍有稠密梯度；天然不罚 vz。上界 = weight * 指令速度。
    "track_linear_velocity": RewardTermCfg(
      func=mdp.track_goal_vel,
      weight=1.75,
      params={"command_name": "twist"},
    ),
    # 机体竖直速度 L2 罚（用户决定 2026-10-31，反"一跳一跳"步态）：
    # 修复前任务内没有任何 vz 约束（命令无 z、跟踪不罚 vz、无 vz 终止、
    # 体态/步态罚项全 0），而 feet_air_time 按步支付 (0.125, 0.35)s 滞空，
    # 4 足腾空的跳跃步态比 trot 多赚 ~40%，跳跃成为纯奖励套利。实测
    # （v12 checkpoint，2500 play 步）：平均 |vz| 0.65 m/s、43% 的步处于
    # 4 足全腾空。权重 -0.5 的标定：跳跃 vz²≈0.5-0.64 -> 罚 ~0.25-0.32/s
    # （≥ 跳跃的 ~0.22/s air_time 套利额，跳跃不再划算）；健康 trot
    # vz²≈0.05-0.10 -> 罚 ~0.03-0.05/s 可忽略；爬墙蹬伸 vz 0.3-0.5 仅
    # 1-2 s -> 全程 ~0.05-0.25，相对 2 分/点的里程碑奖励可忽略，不伤攀爬。
    "base_vz_l2": RewardTermCfg(
      func=mdp.base_vertical_vel_l2,
      weight=-0.1,
    ),
    # 偏航角速度跟踪：站立白拿项，已降权为稳定器。
    "track_angular_velocity": RewardTermCfg(
      func=vv_mdp.track_angular_velocity,
      weight=0.3,  # 1.0 -> 0.3（站立白拿 ~0.95/s，2026-10-25）
      params={"command_name": "twist", "std": math.sqrt(0.2)},
    ),
    # 里程碑 bonus：主要任务报酬。单点入账 =
    #   weight(1.25) × bonus_value(100) × factor(高1.0/低0.2) × dt(0.02)
    #   = 高点 2.5 分 / 低点 0.5 分（2026-11-01 核算，旧注释"400*0.02=8 分"
    #   是 weight=1.0、bonus_value=400 时代的数字，已过时）。
    # 低/高比例的旋钮在各 terrains/config.py 地形块的 low_bonus_ratio（0.2）。
    # v8（2026-10-27）：1000 -> 400——v7 实证 40 分的通关尖峰让 value loss
    # 在 0.001~11.6 间震荡、策略反复崩回；后在 v16 调到 bonus_value=100。
    # hit_radius 0.125（用户 2026-10-29：捕获区直径 25cm）+ 落地接触门控
    # （feet_sensor_name）：跳跃顶点全脚悬空 -> 飞掠捕获区拿不到分，必须
    # 落在点上结算。低值引导点按地形 reward_point_factors 打 0.2 折。
    # 注意：0.125 < 航点 reach_radius(0.3)，航点会先切走——但 7 个点全部
    # 共线于 cy，走向下一点的直线必然扫过当前点捕获泡（0.25m 泡在
    # 0.5m/s 下有 ~0.5s 计奖窗口），lateral_track 压住横向漂移即可命中。
    # 若下轮 reward_point_count 明显偏低，优先查横向漂移。
    "reward_point_bonus": RewardTermCfg(
      func=mdp.reward_point_bonus,
      weight=1.25,
      params={
        "command_name": "twist",
        "hit_radius": 0.125,
        "z_margin": 0.05,
        "min_forward_speed": 0.05,
        "speed_tol": 0.5,
        "command_threshold": 0.1,
        "bonus_value": 100.0,
        "feet_sensor_name": "feet_ground_contact",
      },
    ),
    # 近墙区攀爬塑造：贴近(0.3)+昂首(0.3)+前爪上墙(0.5)，满值 ~1.1，
    # weight 0.5 -> 满值 0.55/s，低于 tracking，只负责搭梯子。
    "wall_climb_shaping": RewardTermCfg(
      func=mdp.wall_climb_shaping,
      weight=0.0,
      params={
        "sensor_name": "feet_ground_contact",
        "asset_cfg": _front_feet(),
      },
    ),
    # ---- 姿态稳定器（站立白拿项，全部降权）----
    "upright": RewardTermCfg(
      func=vv_mdp.flat_orientation,
      weight=0.5,  # 1.0 -> 0.2（站立白拿 ~0.95/s）
      params={
        "std": math.sqrt(0.36),  # sqrt(0.2) 放宽：45° 前倾不重罚，攀爬姿态友好
        "asset_cfg": _trunk(),
      },
    ),
    "pose": RewardTermCfg(
      func=vv_mdp.variable_posture,
      weight=0.55,  # 0.75(base) -> 0.25 -> 0.1（站立白拿 ~0.2/s）
      params={
        "asset_cfg": _all_joints(),
        "command_name": "twist",
        "std_standing": {
          r".*(FR|FL|RR|RL)_(hip|thigh)_joint.*": 0.05,
          r".*(FR|FL|RR|RL)_calf_joint.*": 0.1,
        },
        "std_walking": {
          r".*(FR|FL|RR|RL)_hip_joint.*": 0.315,
          r".*(FR|FL|RR|RL)_thigh_joint.*": 0.325,
          r".*(FR|FL|RR|RL)_calf_joint.*": 0.625,
        },
        "std_running": {
          r".*(FR|FL|RR|RL)_hip_joint.*": 0.325,
          r".*(FR|FL|RR|RL)_thigh_joint.*": 0.424,
          r".*(FR|FL|RR|RL)_calf_joint.*": 0.65,
        },
        "walking_threshold": 0.10,
        "running_threshold": 1.25,
      },
    ),
    # ---- 步态 shaping（走/跑质量）----
    "air_time": RewardTermCfg(
      func=vv_mdp.feet_air_time,
      weight=0.1,
      params={
        "sensor_name": "feet_ground_contact",
        "threshold_min": 0.125,
        # 0.5 -> 0.35（用户 2026-10-29）：奖励窗在 0.35s 处封顶，与下方的
        # air_time_over_penalty 形成窗口/惩罚边界——正常步态摆动相
        # (0.125~0.35s) 照常发钱，抛射式长滞空转罚。
        "threshold_max": 0.35,
        "command_name": "twist",
        "command_threshold": 0.10,
      },
    ),
    # 滞空超限惩罚：脚滞空 >0.35s 的每一步、每一只脚都计一次（weight 为负
    # -> 罚）。弹跳步态全脚长滞空 -> 每步 4 脚满罚，直接对冲 air_time 奖励；
    # 正常步态摆动相不受影响。权重与 air_time 对称（-0.475）。
    "air_time_over_penalty": RewardTermCfg(
      func=vv_mdp.feet_air_time_over_penalty,
      weight=-0.1,
      params={
        "sensor_name": "feet_ground_contact",
        "threshold": 0.5,
        "command_name": "twist",
        "command_threshold": 0.10,
      },
    ),
    "foot_clearance": RewardTermCfg(
      func=vv_mdp.feet_clearance,
      weight=-0.25,
      params={
        "asset_cfg": _feet_sites(),
        "command_name": "twist",
        "command_threshold": 0.05,
        "target_height": -0.145,  # 机体系目标摆动高度（Go1 ~10cm 离地）
      },
    ),
    # 摆动峰值欠抬惩罚（v5 抬脚包核心：健康步态抬脚仅 2cm 会卡任何 >=3cm 坎）。
    # 落地评估；欠抬重罚(1.0)/过抬轻罚(0.35)；直立门控，摔倒不罚。
    # 注意：翻 0.45m 墙时过抬一次性约 -1.4（target 0.15 + 0.35 系数），
    # 相对 20 分 bonus 可接受，但若攀爬期拉扯明显可调低过抬系数。
    "foot_swing_height": RewardTermCfg(
      func=vv_mdp.feet_swing_height,
      weight=-0.0,  # -0.125 -> -0.5（v5 抬脚包）
      params={
        "sensor_name": "feet_ground_contact",
        "target_height": 0.1,
        "command_name": "twist",
        "command_threshold": 0.05,
        "asset_cfg": _feet_sites(),
        "height_sensor_name": None,  # 用机体系相对高度，不用射线
      },
    ),
    "foot_slip": RewardTermCfg(
      func=vv_mdp.feet_slip,
      weight=-0.3,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.05,
        "asset_cfg": _feet_sites(),
      },
    ),
    "feet_air_time_variance": RewardTermCfg(
      func=vv_mdp.feet_air_time_variance_penalty,
      weight=0.0,
      params={"sensor_name": "feet_ground_contact", "asset_cfg": _robot()},
    ),
    "soft_landing": RewardTermCfg(
      func=vv_mdp.soft_landing,
      weight=-0.0001,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.10,
      },
    ),
    # 踝击拖步惩罚（EP feet_stumble）：脚尖横向冲击 > 垂直支撑时罚。
    "stumble": RewardTermCfg(
      func=vv_mdp.stumble_penalty,
      weight=0.0,
      params={"sensor_names": ["feet_ground_contact"]},
    ),
    # ---- 步态对称（trot 先验）----
    # v8（2026-10-27）：-0.2/-0.1 -> -0.05/-0.02。v7 好阶段（iter 4400）里
    # action_mirror 是最重惩罚（-0.237/s），而攀爬本质不对称，这两项在
    # 攀爬期是反向约束。保留小权重维持 trot 先验，不再压制攀爬姿态。
    "action_mirror": RewardTermCfg(
      func=vv_mdp.action_mirror,
      weight=0.0,
      params={
        "asset_cfg": _robot(),
        "mirror_joints": [["FR.*", "RL.*"], ["FL.*", "RR.*"]],
      },
    ),
    "action_sync": RewardTermCfg(
      func=vv_mdp.action_sync,
      weight=0.0,
      params={
        "asset_cfg": _robot(),
        "joint_groups": [(".*_hip_joint",), (".*_thigh_joint",), (".*_calf_joint",)],
      },
    ),
    "gait_force_sync": RewardTermCfg(
      func=vv_mdp.gait_force_sync,
      weight=0.0,
      params={
        "std": 0.1,
        "max_err": 0.2,
        "sensor_name": "feet_ground_contact",
        "asset_cfg": _gait_sites(),
        "pairs": [["FL", "RR"], ["FR", "RL"]],  # trot 对角同步
      },
    ),
    "gait_force_async": RewardTermCfg(
      func=vv_mdp.gait_force_async,
      weight=0.0,
      params={
        "std": 0.1,
        "max_err": 0.2,
        "sensor_name": "feet_ground_contact",
        "asset_cfg": _gait_sites(),
        "pairs": [["FL", "FR"], ["RL", "RR"]],  # 相邻反同步
      },
    ),
    # ---- 正则 / 平滑 ----
    "action_rate_l2": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=-0.008),
    "j_vel_l2": RewardTermCfg(func=envs_mdp.joint_vel_l2, weight=-0.0013),
    "dof_pos_limits": RewardTermCfg(func=envs_mdp.joint_pos_limits, weight=-1.0),
    "energy_save": RewardTermCfg(
      func=vv_mdp.energy_saving, weight=-1e-05, params={"asset_cfg": _robot()}
    ),
    # ---- 机体角动量 / 高度 / 进度（当前关闭，保留旋钮）----
    "body_ang_vel": RewardTermCfg(
      func=vv_mdp.body_angular_velocity_penalty,
      weight=0.0,  # 关闭；打开即启用躯干角速度惩罚
      params={"asset_cfg": _trunk()},
    ),
    "angular_momentum": RewardTermCfg(
      func=vv_mdp.angular_momentum_penalty,
      weight=0.0,  # 关闭
      params={"sensor_name": "robot/root_angmom"},
    ),
    "base_height": RewardTermCfg(
      func=vv_mdp.track_base_height,
      weight=0.0,  # 关闭；打开用于惩罚蹲伏
      params={
        "target_height": 0.28,
        "asset_cfg": _robot(),
        "sensor_name": "ray_base",
      },
    ),
    "progress": RewardTermCfg(
      func=vv_mdp.progress_reward,
      weight=0.0,  # 关闭（方向信息已由航点命令携带）
      params={"command_name": "twist", "threshold": 0.1},
    ),
    # ---- 身体碰撞惩罚：光滑斜率型力度缩放（2026-10-27）----
    # 头/大腿/小腿撞地形按**力度**扣分，撞得越重罚得越多，且**全程连续可导**：
    #   scale(f) = 0.1 + 1.9 * (1 - exp(-f / 16.7))    （f = 该步峰值接触力）
    #   最终惩罚 = weight × scale(f)
    # 数值：0N->0.1×、5N->0.49×、20N->1.33×、50N->1.91×、100N->1.99×
    # 说明:
    # - 没有"阈值以下不罚"的跃变，也就不存在贴地蹭在阈值以下的可行白嫖区；
    # - 严格上限 2×weight 与"处处有斜率"不可兼得（硬截断=零斜率平台），
    #   故用指数饱和逼近：50N 已到 1.91×，实用上等同封顶但保持可导。
    # 实现见 mdp.rewards.contact_penalty_force_scaled（返回倍数）。
    # 传感器侧 force 历史 / maxforce 归约见下方 sensor 循环——缺一不可，
    # 否则 force_history 为 None 会退回"有接触即 1.0×weight"。
    "head_collision": RewardTermCfg(
      func=mdp.contact_penalty_force_scaled,
      weight=-0.75,
      params={
        "sensor_name": "head_ground_contact",
        "scale_min": 0.1,
        "scale_max": 2.0,
        "force_knee": 16.7,
      },
    ),
    "thigh_collision": RewardTermCfg(
      func=mdp.contact_penalty_force_scaled,
      weight=-0.5,
      params={
        "sensor_name": "thigh_ground_contact",
        "scale_min": 0.1,
        "scale_max": 3.0,
        "force_knee": 16.7,
      },
    ),
    "calf_collision": RewardTermCfg(
      func=mdp.contact_penalty_force_scaled,
      weight=-0.25,
      params={
        "sensor_name": "calf_ground_contact",
        "scale_min": 0.1,
        "scale_max": 3.0,
        "force_knee": 16.7,
      },
    ),
    # Opt in during the flat-start A/B. At dt=0.02, weight -25 charges
    # one guide point's worth of task reward on the reset-causing impact.
    "flat_spawn_collision": RewardTermCfg(
      func=mdp.flat_spawn_collision,
      weight=0.0,
      params={"asset_cfg": _robot()},
    ),
  }

  # ============================================================
  # 2. 终止表（整表替换，6 项全部显式）
  # ============================================================
  # 2026-11-01（用户决定）：fell_into_pit 取消注册并删除——当前地形集无坑
  # 可兜底（platform_gap 的跨缝坑由碰撞/倾倒终止或超时接住），且绝对世界
  # 系 z 阈值会误杀逆台阶列的坑底出生（origin z 低至 ≈ -1.26 m）。
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
    # 倾角终止 85°：60-85° 攀爬俯仰放行，真翻倒立即重置（v7 恢复；
    # 不做列豁免——单地形下列豁免=全环境豁免=没有终止）。
    "fell_over": TerminationTermCfg(
      func=envs_mdp.bad_orientation,
      params={"limit_angle": math.radians(85.0)},
    ),
    # 躯干（机身）接触地形终止（2026-10-27 移除列豁免 + 力度门控）：
    # 机身与地面/墙的接触力 > force_threshold(5 N) 才终止。轻蹭（贴墙滑过、
    # 擦碰）不判死，真正的撞击（摔倒砸地）立即重置。
    # 传感器不含脚/小腿/大腿/头（那三类分别走碰撞惩罚/头惩罚）；传感器已
    # 在上面的 sensor 循环里开启 force 字段 + 子步历史，否则本阈值失效。
    "illegal_contact": TerminationTermCfg(
      func=mdp.illegal_contact_excluding,
      params={
        "sensor_name": "nonfoot_ground_touch",
        "exempt_terrain_types": (),
        "force_threshold": 5.0,  # 牛顿；>5N 视为撞击
      },
    ),
    # 通关：越过最后一个奖励点 + margin（且 y 偏差不大防蹭线）。
    "parkour_completed": TerminationTermCfg(
      func=mdp.parkour_completed,
      params={"asset_cfg": _robot(), "margin": 0.4},
    ),
    # 速度违反：倒退/停滞超阈值（高难度行才启用）。
    "vel_violate": TerminationTermCfg(
      func=mdp.vel_violate,
      params={"command_name": "twist", "threshold": 1.5, "min_level": 3},
    ),
    # 越界：横向偏离 / 倒退过远（绕行兜底）。
    "out_of_bounds": TerminationTermCfg(
      func=mdp.out_of_bounds,
      params={"asset_cfg": _robot(), "max_y_offset": 3.5, "max_back_x": 3.5},
    ),
  }

  # ============================================================
  # 3. 课程表（整表替换，3 项全部显式）
  # ============================================================
  cfg.curriculum = {
    # 地形难度：奖励点通过率驱动（>=0.5 升行，<=0 降行）。
    # 旧 distance>4m 判据在有墙 patch 上失真（走平地也升行）。
    "terrain_levels": CurriculumTermCfg(
      func=mdp.terrain_levels_by_pass_rate,
      params={
        "bonus_term_name": "reward_point_bonus",
        "promote_rate": 0.5,
        "demote_rate": 0.0,
      },
    ),
    # 前进速度上限：归一化跟踪分 > 0.8 时 +0.2，封顶 1.0。
    "command_vel": CurriculumTermCfg(
      func=mdp.commands_vel_score,
      params={
        "command_name": "twist",
        "reward_term_name": "track_linear_velocity",
        "score_threshold": 0.8,
        "increment": 0.2,
        "vel_x_min": 0.2,
        "vel_x_cap": 1.0,
      },
    ),
    # 航点限时：通过率 > 0.8 时基础限时 -1s，下限 3s。
    "waypoint_timeout": CurriculumTermCfg(
      func=mdp.waypoint_timeout_schedule,
      params={
        "command_name": "twist",
        "bonus_term_name": "reward_point_bonus",
        "score_threshold": 0.8,
        "decrement": 1.0,
        "timeout_min": 3.0,
      },
    ),
  }

  # ============================================================
  # 4. 命令（航点制，全部字段显式）
  # ============================================================
  # 每步指向下一个奖励点：机体系 [vx, vy] = 指向航点的单位方向 × 幅值，
  # wz = 朝向航点的 P 控制。z 线速度不存在：方向在世界系强制 z=0 后转
  # 机体系并只取 xy（waypoint_command._compute_direction_command）。
  cfg.commands["twist"] = mdp.WaypointVelocityCommandCfg(
    entity_name="robot",
    ranges=UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(0.4, 0.8),  # 由 command_vel 课程逐步升到 (0.2, 1.0)
      lin_vel_y=(0.0, 0.0),  # 占位：方向来自航点，不独立采样
      ang_vel_z=(-1.0, 1.0),  # wz 裁剪范围
    ),
    resampling_time_range=(1e9, 1e9),  # 幅值每回合采样一次
    heading_control_stiffness=1.5,
    reach_radius=0.3,  # 航点到达半径（勿小于 reward_point_bonus.hit_radius）
    z_margin=0.05,
    pass_margin=0.2,
    waypoint_timeout=10.0,  # 基础限时，由 waypoint_timeout 课程收紧
    timeout_speed_factor=1.3,  # 可行性下限系数
    rel_standing_envs=0.05,  # 5% 概率零指令（站立）
    # -- 台阶列 heading 模式（2026-11-01 用户定版）--
    # 无奖励点的原生台阶列跑 mjlab 原生 heading 命令：速度幅值（静态范围，
    # 不参与航点提速课程）+ 朝向目标 P 控；heading 全向 ±π。bonus 列
    # （platforms / platform_gap / crawl）保持航点模式不变。
    heading_terrain_names=("pyramid_stairs", "pyramid_stairs_inv"),
    heading_speed_range=(0.2, 0.5),
    heading_range=(-math.pi, math.pi),
    debug_vis=True,
  )

  # ============================================================
  # 5. 观测（parkour 仅覆盖深度项；其余继承 base/go1 层）
  # ============================================================
  # 继承的 actor 项（全部 10 帧历史）：base_ang_vel / projected_gravity /
  # joint_pos / joint_vel / actions / command；critic 额外有 base_lin_vel、
  # foot_* 特权项与 height_scan(289 点, scale 1/3)。
  # 深度：wmp_go1 量纲 [-0.5, 0.5]，3 帧历史 + 15% 整帧随机失效（模拟实机
  # 反光/丢帧，逼策略回退本体感知）；play 时 env_cfgs.py 将 dropout 置 0。
  cfg.observations["actor"].terms["depth"] = ObservationTermCfg(
    func=mdp.depth_camera_normalized,
    params={
      "sensor_cfg": SceneEntityCfg("depth_camera"),
      "far_clip": 3.0,
      "dropout_prob": 0.15,
    },
    history_length=3,  # CNN actor 从观测管理器读取实际帧数。
    flatten_history_dim=True,
    delay_min_lag=2,
    delay_max_lag=5,
    delay_hold_prob=0.1,
    delay_update_period=2,
    # ±5cm 原始深度噪声换算到归一化量纲（1/3 每 m）。
    noise=Unoise(n_min=-0.017, n_max=0.017),
  )
  # 深度传感器量程 4.0 -> 3.0（wmp_go1 近量程实机验证配置）。
  #
  # 碰撞类传感器统一改造成**真·力度门控**（2026-10-27，用户要求）：
  # 这三个传感器原来虽然声明了 force 字段，但
  #   (a) history_length=0 -> force_history is None
  #       -> self_collision_cost / illegal_contact 回退到 found（任意接触计数）
  #       -> 配置里的 force_threshold 被静默忽略；
  #   (b) reduce="none" -> 官方注释 "fast, non-deterministic"：
  #       多个接触对里**任取一个**上报，可能报的是零载荷接触，力值不可用。
  # 因此必须同时补 history_length 与 maxforce，阈值判断才有意义。
  _force_gated_sensors = {
    "nonfoot_ground_touch",  # 机身 -> illegal_contact 终止（>5N 才算撞击）
    "calf_ground_contact",  # 小腿 -> calf_collision 斜率扣分
    "thigh_ground_contact",  # 大腿 -> thigh_collision 斜率扣分
    "head_ground_contact",  # 头部 -> head_collision 斜率扣分
  }
  for sensor in cfg.scene.sensors:
    if sensor.name == "depth_camera":
      sensor.max_distance = 3.0
    if sensor.name in _force_gated_sensors:
      sensor.fields = ("found", "force")
      # = decimation(4)：覆盖一个控制步内的全部物理子步。瞬时冲击可能只
      # 出现在某个子步，不记历史会漏检。
      sensor.history_length = cfg.decimation
      # "maxforce" = 取最强接触力；"none" 的力值不可用于阈值判断。
      sensor.reduce = "maxforce"

  # ============================================================
  # 6. 事件（出生 / 相机；其余 DR 继承 go1 层）
  # ============================================================
  # 出生：固定 yaw 朝世界 +x，收紧 xy 随机（障碍链附近留自由半径）。
  # 想做"出生点课程"（缩短到首个奖励点的时间）就改这里的 x 范围。
  cfg.events["reset_base"] = EventTermCfg(
    func=envs_mdp.reset_root_state_uniform,
    mode="reset",
    params={
      "pose_range": {
        "x": (-0.2, 0.2),
        "y": (-0.3, 0.3),
        "z": (0.01, 0.05),
        "yaw": (0.0, 0.0),
      },
      "velocity_range": {},
    },
  )
  # 相机俯仰随机化：每 env 固定随机下俯 15-25° + 偏航 ±2°（wmp_go1 实机
  # 配置）。符号：quat_from_euler_xyz 的 pitch 为正 = 下俯（2026-10-15 实证）。
  cfg.events["cam_quat"] = EventTermCfg(
    func=envs_mdp.dr.site_quat,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot", site_names="head"),
      "pitch_range": (math.radians(15.0), math.radians(25.0)),
      "yaw_range": (math.radians(-2.0), math.radians(2.0)),
    },
  )
  # 继承自 velocity_vision/config/go1/env_cfgs.py 的事件（勿在此重复）：
  # reset_robot_joints / push_robot / foot_friction / encoder_bias /
  # body_inertia_mass / cam_pos / dof_friction / dof_damping /
  # actuator_gains / joint_armature / effort_limits


def apply_full_course_play_overrides(cfg: ManagerBasedRlEnvCfg) -> None:
  """全地形 play（用户需求 2026-11-03）：把「按地形分类」的网格换成一条直线。

  训练用 :data:`PARKOUR_TERRAINS_CFG` 的五列网格（每列一种地形，play 时
  机器人各自只跑自己那一列）。本函数把地形换成
  :data:`FULL_PARKOUR_TERRAINS_CFG` 的**单列 32 m 直线跑道**：

      crawl(低趴过横杆) -> platforms(翻越高台)
      -> pyramid_stairs(上下台阶：边缘进 = 先上台阶，到顶台后再下台阶)
      -> platform_gap(高台+跨缝，压轴收尾；段序 2026-11-04 调整)

  并把命令切成 ``chain_tail_goal`` 模式：方向**始终指向整条线终点**（奖励
  点链的最后一个点；末段为 gap 时即其自身的终点引导点，末段无奖励点时由
  链条补终值点，见 ``BoxStraightChainTerrainCfg`` 的条件补点规则），机器人
  依次前进穿过所有地形。各段自身的奖励点仍然保留、照常结算 bonus，只是
  不再作为逐段航点目标。

  难度：10 行阶梯原样沿用，同一行内四段共用同一 ``difficulty``；行号由
  ``play.py`` 的 ``--terrain-level`` 选择（不指定时从 0 行 = 最易起步）。
  注意与既有 play 语义一致：地形课程 ``terrain_levels_by_pass_rate`` 仍在
  运行，通关（奖励点通过率 >= 0.5）后 env 会被抬到下一行，即 ``--terrain-
  level`` 只是**初始**行；想全程锁定同一档请在 play 期间观察行号，或按需
  停用该课程项（本次未改，保持既有行为）。

  只在 play 调用；训练 cfg 不受影响（训练仍是五列网格 + 自适应航点链）。

  Args:
    cfg: 由 ``unitree_go1_parkour_env_cfg(play=True)`` 构建的 parkour env cfg。

  Raises:
    ValueError: 当前 task 不是 parkour（没有生成器地形 / 没有
      WaypointVelocityCommand 的 "twist" 命令）时——``--full-terrain`` 是
      parkour 专属开关，用错 task 必须响亮失败，而不是静默换掉别的任务地形。
  """
  terrain = cfg.scene.terrain
  if terrain is None or terrain.terrain_generator is None:
    raise ValueError(
      "--full-terrain requires a 'generator' terrain (terrain_type='generator' "
      "with a terrain_generator); the current task has none. It is a parkour "
      "task option only."
    )
  cmd = cfg.commands.get("twist")
  if not isinstance(cmd, mdp.WaypointVelocityCommandCfg):
    raise ValueError(
      "--full-terrain requires the parkour waypoint command ('twist' as "
      "WaypointVelocityCommandCfg); it is a parkour task option only."
    )

  # 单列直线跑道。deepcopy：避免运行期生成器把模块级全局 cfg 的段 size 改掉
  # （TerrainGenerator.__init__ 会把 sub_terrains 的 size 设成网格 size）。
  terrain.terrain_generator = deepcopy(FULL_PARKOUR_TERRAINS_CFG)
  # 出生列显式锁定（单列时轮询本来也全落 col0；写死防止以后加列走散）。
  terrain.spawn_terrain_names = ("full_course",)
  # 2026-11-04：训练 override 配了 spawn_terrain_probs=(0.75, 0.25)（长度 2），
  # 与本 override 的单列名单长度不一致会触发 _resolve_spawn_probs 的 1:1
  # 校验直接报错——单列路线没有加权可言，这里显式清掉。
  terrain.spawn_terrain_probs = None
  # 从最易行起步（继承层已有 0，这里重申，因为 --terrain-level 的默认语义
  # 依赖它；不指定时 play 从 row 0 开始，之后由课程按通过率逐行递增难度）。
  terrain.max_init_terrain_level = 0

  # 命令方向恒定指向链尾：整条线只有最后一列地形，且它的奖励点链尾 = 路线
  # 终点，因此两者天然一致。
  cmd.chain_tail_goal = True
  # 单列路线带奖励点、且已无 pyramid_stairs 独立的列，清空列级 heading 分发
  # （否则构造命令时会打印「heading_terrain_names 匹配不到列」的 warning）。
  cmd.heading_terrain_names = ()
  # 全地形 play 是"演示整条线"，通常 num_envs=1 且回合无限：保留训练期
  # 5% 的零指令站立概率会让唯一那只狗有 5% 概率整回合站着不动（看起来像
  # 坏了）。play 专属清零，保证每次 play 都给出前进指令。
  cmd.rel_standing_envs = 0.0

  # 单列 + max_init=0 意味着**所有 env 都出生在同一条线的同一个起点**（复核
  # D-1 实测 num_envs>1 时唯一 origin 数恒为 1）：多只狗会完全重叠。默认
  # play 是 num_envs=1 不受影响，但用户显式加 --num-envs 时需要知道这一点，
  # 所以这里给出明确 warning，而不是静默重叠。
  if cfg.scene.num_envs > 1:
    print(
      f"[WARN]: --full-terrain is ONE straight-line course; all "
      f"{cfg.scene.num_envs} envs spawn at the same start point and will "
      "overlap. Use --num-envs 1 (default) for a clean view."
    )

  print(
    "[INFO]: Full-terrain play enabled: one straight-line course "
    f"(crawl -> platforms -> pyramid_stairs -> platform_gap, "
    f"{terrain.terrain_generator.size[0]:.0f} m long); command aims at the "
    "course finish."
  )
