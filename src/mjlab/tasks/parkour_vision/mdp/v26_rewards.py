"""Relax pitch and joint posture only on V26 wall and crawl columns."""

import torch

from . import v25d_rewards


def moving_upright(env, std, asset_cfg):
  # Use exactly the trunk gravity projection used by the Go1 upright term.
  from mjlab.utils.lab_api.math import quat_apply_inverse

  tracker = env.reward_manager.get_term_cfg("track_linear_velocity").func
  robot = env.scene[asset_cfg.name].data
  quat = robot.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
  gravity = quat_apply_inverse(quat, robot.gravity_vec_w)
  route = tracker.route[env.scene.terrain.terrain_types]
  # Keep roll fully constrained. Only ten percent of pitch error remains.
  pitch = torch.where(route, 0.1, 1.0) * gravity[:, 0].square()
  return tracker.credit * torch.exp(-(pitch + gravity[:, 1].square()) / std**2)


class MovingPose(v25d_rewards.MovingPose):
  def __call__(self, env, **params):
    # Preserve the original V25D timers and speed-dependent joint tolerances.
    score = super().__call__(env, **params)
    tracker = env.reward_manager.get_term_cfg("track_linear_velocity").func
    route = tracker.route[env.scene.terrain.terrain_types]
    return torch.where(route, 0.2 * score, score)
