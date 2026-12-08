"""Shared expert states for G1 reset and AMP transition sampling."""

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.managers import EventTermCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _amp_features(
  root_pose: torch.Tensor,
  root_vel_w: torch.Tensor,
  joint_pos: torch.Tensor,
  joint_vel: torch.Tensor,
) -> torch.Tensor:
  """Build the same 68 features for live and recorded G1 states."""
  quat = root_pose[:, 3:7]
  gravity_w = quat.new_tensor((0.0, 0.0, -1.0)).expand(len(quat), -1)
  return torch.cat(
    (
      joint_pos,
      joint_vel,
      quat_apply_inverse(quat, gravity_w),
      quat_apply_inverse(quat, root_vel_w[:, :3]),
      quat_apply_inverse(quat, root_vel_w[:, 3:6]),
      root_pose[:, 2:3],
    ),
    dim=-1,
  )


class ResetFromG1Expert(ManagerTermBase):
  def __init__(self, cfg: EventTermCfg, env: "ManagerBasedRlEnv"):
    super().__init__(env)
    self.robot = env.scene["robot"]
    motion_file = Path(cfg.params["motion_file"]).expanduser()
    if not motion_file.is_file():
      raise FileNotFoundError(
        f"G1 expert file missing: {motion_file}. Convert UFO LaFAN with "
        "scripts/convert_g1_lafan_reach.py and set MJLAB_G1_REACH_MOTIONS."
      )
    with np.load(motion_file, allow_pickle=False) as data:
      names = data["joint_names"].tolist()
      robot_names = self.robot.joint_names
      if len(names) != 29 or len(robot_names) != 29 or set(names) != set(robot_names):
        raise ValueError(f"{motion_file}: expected the 29 named Unitree G1 joints.")
      if not math.isclose(float(data["frame_dt"]), env.step_dt, rel_tol=1e-6):
        raise ValueError(
          f"{motion_file}: expert frame interval must equal {env.step_dt}s."
        )
      order = [names.index(name) for name in robot_names]
      self.root_pose = self._read_tensor(data["root_pose"], 7)
      self.root_vel = self._read_tensor(data["root_vel"], 6)
      self.joint_pos = self._read_tensor(data["joint_pos"], 29)[:, order]
      self.joint_vel = self._read_tensor(data["joint_vel"], 29)[:, order]
      lengths = data["clip_lengths"]
      count = len(self.root_pose)
      if (
        lengths.ndim != 1
        or not len(lengths)
        or not np.issubdtype(lengths.dtype, np.integer)
        or np.any(lengths < 2)
        or lengths.sum() != count
        or any(
          len(state) != count
          for state in (self.root_vel, self.joint_pos, self.joint_vel)
        )
      ):
        raise ValueError(f"{motion_file}: expert arrays and clip lengths disagree.")
      last_frame = torch.as_tensor(lengths.cumsum() - 1, device=self.device)

    # Adjacent frames are expert transitions only if they belong to the same clip.
    valid_starts = torch.ones(count, device=self.device, dtype=torch.bool)
    valid_starts[last_frame] = False
    self.transition_ids = valid_starts.nonzero().flatten()
    self.amp = _amp_features(
      self.root_pose, self.root_vel, self.joint_pos, self.joint_vel
    )

  def _read_tensor(self, value: np.ndarray, columns: int) -> torch.Tensor:
    if value.ndim != 2 or value.shape[1] != columns or not np.isfinite(value).all():
      raise ValueError(f"Expected a finite G1 expert array with {columns} columns.")
    return torch.as_tensor(value, dtype=torch.float32, device=self.device)

  def __call__(
    self, env: "ManagerBasedRlEnv", env_ids: torch.Tensor, motion_file: str
  ) -> None:
    del motion_file
    frames = torch.randint(len(self.root_pose), (len(env_ids),), device=self.device)
    root_pose = self.root_pose[frames].clone()
    origins = env.scene.env_origins[env_ids]
    # Anchor motion clips to their own environment on the shared plane.
    root_pose[:, :2] = origins[:, :2]
    root_pose[:, 2] += origins[:, 2]
    root_state = torch.cat((root_pose, self.root_vel[frames]), dim=-1)
    self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)
    self.robot.write_joint_state_to_sim(
      self.joint_pos[frames], self.joint_vel[frames], env_ids=env_ids
    )

  def policy_amp(self, env_ids: torch.Tensor | None) -> torch.Tensor:
    ids = slice(None) if env_ids is None else env_ids
    data = self.robot.data
    root_pose = data.root_link_pose_w[ids].clone()
    root_pose[:, 2] -= self._env.scene.env_origins[ids, 2]
    return _amp_features(
      root_pose, data.root_link_vel_w[ids], data.joint_pos[ids], data.joint_vel[ids]
    )

  def feed_forward_generator(self, num_mini_batch: int, mini_batch_size: int):
    for _ in range(num_mini_batch):
      sampled = torch.randint(
        len(self.transition_ids), (mini_batch_size,), device=self.device
      )
      frames = self.transition_ids[sampled]
      yield self.amp[frames], self.amp[frames + 1]
