"""V25D: speed tracking and progress on straight, world +X obstacle routes."""

import torch

from mjlab.tasks.velocity_vision import mdp as vv_mdp
from mjlab.terrains.terrain_generator import resolve_curriculum_column_names


def speed_score(velocity, command, wall, sigma=0.25, allowance=0.1):
  """WMP-style error in the target frame. Only forward overspeed is relaxed."""
  speed = command.norm(dim=-1)
  direction = command / speed.clamp_min(1e-6).unsqueeze(-1)
  along = (velocity * direction).sum(-1)
  error = velocity - command
  excess = (along - speed - allowance).clamp_min(0)
  relaxed = error - excess.unsqueeze(-1) * direction
  moving = speed > 0.05
  error = torch.where((wall & moving).unsqueeze(-1), relaxed, error)
  # At 0.2 m/s a stationary robot would earn exp(-0.04/0.25) = 85%.
  # Require forward motion as well. Exact tracking peaks at 1 for all speeds.
  completion = (along / speed.clamp_min(0.05)).clamp(0, 1)
  return torch.exp(-error.square().sum(-1) / sigma) * torch.where(
    moving, completion, 1.0
  )


class RouteTracking:
  """Compute first, before posture terms. Keep progress independent per episode."""

  def __init__(self, cfg, env):
    generator = env.scene.terrain.cfg.terrain_generator
    names = resolve_curriculum_column_names(generator)
    self.wall = torch.tensor([n == "platforms" for n in names], device=env.device)
    self.route = torch.tensor(
      [n in ("platforms", "crawl") for n in names], device=env.device
    )
    self.anchor = torch.full((env.num_envs,), float("nan"), device=env.device)
    self.elapsed = torch.zeros_like(self.anchor)
    self.credit = torch.ones_like(self.anchor)

  def reset(self, env_ids):
    self.anchor[env_ids] = float("nan")
    self.elapsed[env_ids] = 0
    self.credit[env_ids] = 1

  def update_progress(self, x, active, dt, distance, grace, fade):
    # Only new ground counts. Reversing and returning to the same spot
    # cannot restart the grace period. Never apply world-X rules on stairs.
    advance = x >= self.anchor + distance
    restart = advance | self.anchor.isnan() | ~active
    self.anchor.copy_(torch.where(restart, x, self.anchor))
    self.elapsed.copy_(torch.where(restart, 0.0, self.elapsed + dt))
    self.credit.copy_(1 - ((self.elapsed - grace) / fade).clamp(0, 1))

  def __call__(
    self, env, command_name, distance=0.05, grace=0.8, fade=0.4, directional_stairs=False
  ):
    robot = env.scene["robot"].data
    command = env.command_manager.get_term(command_name)
    cmd = command.command[:, :2]
    cols = env.scene.terrain.terrain_types
    velocity = robot.root_link_lin_vel_b[:, :2]
    position = robot.root_link_pos_w[:, 0]
    active = self.route[cols]
    if directional_stairs:
      # A robot circling the landing can match body X speed indefinitely.
      # Compare world XY velocity with the fixed episode heading on stairs.
      stairs = command._heading_mask()
      direction = command.heading_direction_w
      velocity = torch.where(stairs[:, None], robot.root_link_lin_vel_w[:, :2], velocity)
      cmd = torch.where(stairs[:, None], direction * cmd[:, :1], cmd)
      # Use the same direction for the progress high-water mark. Turning
      # the body or returning to a previous position cannot reset the timer.
      offset = robot.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
      position = torch.where(stairs, (offset * direction).sum(-1), position)
      active = active | stairs
    self.update_progress(
      position,
      active & ~command.is_standing_env & (command.speed > 0.05),
      env.step_dt,
      distance,
      grace,
      fade,
    )
    score = speed_score(velocity, cmd, self.wall[cols])
    return self.credit * score


def _credit(env):
  return env.reward_manager.get_term_cfg("track_linear_velocity").func.credit


def moving_upright(env, **params):
  return _credit(env) * vv_mdp.flat_orientation(env, **params)


def moving_yaw(env, **params):
  return _credit(env) * vv_mdp.track_angular_velocity(env, **params)


def moving_air_time(env, **params):
  return _credit(env) * vv_mdp.feet_air_time(env, **params)


class MovingPose(vv_mdp.variable_posture):
  def __call__(self, env, **params):
    return _credit(env) * super().__call__(env, **params)
