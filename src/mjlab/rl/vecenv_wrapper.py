from collections.abc import Callable

import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.sensor.raycast_sensor import RayCastSensor
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.spaces import Space


class RslRlVecEnvWrapper(VecEnv):
  # AMP observation layout registry.
  # Key = observation dimension expected by AMP runner/discriminator.
  # Value = builder method that assembles the corresponding feature order.
  _AMP_OBS_REGISTRY: dict[int, str] = {
    36: "_build_amp_obs_36",
    37: "_build_amp_obs_37",
    43: "_build_amp_obs_43",
  }

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    clip_actions: float | None = None,
    amp_enabled: bool = False,
  ):
    self.env = env
    self.clip_actions = clip_actions
    self.amp_enabled = amp_enabled

    self.num_envs = self.unwrapped.num_envs
    self.device = torch.device(self.unwrapped.device)
    self.max_episode_length = self.unwrapped.max_episode_length
    self.num_actions = self.unwrapped.action_manager.total_action_dim
    self._modify_action_space()
    self.reset_env_ids = torch.empty(0, dtype=torch.long, device=self.device)
    self._terminal_amp_obs: torch.Tensor | None = None
    self._amp_observation_provider: Callable[[torch.Tensor | None], torch.Tensor] | None = None
    self._amp_joint_ids: torch.Tensor | None = None
    self._amp_site_ids: torch.Tensor | None = None
  # Keep legacy 36D AMP obs by default for backward compatibility.
  # Actual value is overridden by runner config (amp_expected_obs_dim)
  # via set_amp_obs_dim() before AMP data loading starts.
    self.amp_obs_dim: int = 36

    # Reset at the start since rsl_rl does not call reset.
    self.env.reset()

  @property
  def cfg(self) -> ManagerBasedRlEnvCfg:
    return self.unwrapped.cfg

  @property
  def render_mode(self) -> str | None:
    return self.env.render_mode

  @property
  def observation_space(self) -> Space:
    return self.env.observation_space

  @property
  def action_space(self) -> Space:
    return self.env.action_space

  @classmethod
  def class_name(cls) -> str:
    return cls.__name__

  @property
  def unwrapped(self) -> ManagerBasedRlEnv:
    return self.env.unwrapped

  # Properties.

  @property
  def episode_length_buf(self) -> torch.Tensor:
    return self.unwrapped.episode_length_buf

  @property
  def step_dt(self) -> float:
    """Environment control step (seconds) expected by AMP motion sampling."""
    return self.unwrapped.step_dt

  @episode_length_buf.setter
  def episode_length_buf(self, value: torch.Tensor) -> None:  # pyright: ignore[reportIncompatibleVariableOverride]
    self.unwrapped.episode_length_buf = value

  def seed(self, seed: int = -1) -> int:
    return self.unwrapped.seed(seed)

  def get_observations(self) -> TensorDict:
    obs_dict = self.unwrapped.observation_manager.compute()
    return TensorDict(obs_dict, batch_size=[self.num_envs])

  def reset(self) -> tuple[TensorDict, dict]:
    self._terminal_amp_obs = None
    obs_dict, extras = self.env.reset()
    return TensorDict(obs_dict, batch_size=[self.num_envs]), extras

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
    self._terminal_amp_obs = None
    if self.clip_actions is not None:
      actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
    obs_dict, rew, terminated, truncated, extras = self.env.step(actions)
    term_or_trunc = terminated | truncated
    assert isinstance(rew, torch.Tensor)
    assert isinstance(term_or_trunc, torch.Tensor)
    dones = term_or_trunc.to(dtype=torch.long)
    self.reset_env_ids = term_or_trunc.nonzero(as_tuple=False).squeeze(-1)
    if self.amp_enabled:
      extras["amp_obs"] = self.get_amp_obs_for_expert_trans()
    if not self.cfg.is_finite_horizon:
      extras["time_outs"] = truncated
    return (
      TensorDict(obs_dict, batch_size=[self.num_envs]),
      rew,
      dones,
      extras,
    )

  def close(self) -> None:
    return self.env.close()

  def set_amp_observation_provider(
    self, provider: Callable[[torch.Tensor | None], torch.Tensor], obs_dim: int
  ) -> None:
    """Use a task-specific AMP layout for both live and pre-reset samples."""
    self._amp_observation_provider = provider
    self.amp_obs_dim = obs_dim
    self._terminal_amp_obs = None

  def set_terminal_amp_capture(self, enabled: bool) -> None:
    """Opt in to collecting AMP observations before automatic resets."""
    self._terminal_amp_obs = None
    self.unwrapped.pre_reset_observer = (
      self._capture_terminal_amp_obs if enabled else None
    )

  def _capture_terminal_amp_obs(self, env_ids: torch.Tensor) -> None:
    # The physics step leaves derived poses one substep behind qpos/qvel.
    # Refresh them and the AMP height ray from the same pre-reset state.
    sim = self.unwrapped.sim
    sim.forward()
    ray_base = self.unwrapped.scene.sensors.get("ray_base")
    if self.amp_obs_dim == 43 and isinstance(ray_base, RayCastSensor):
      sim.sense_raycast(ray_base)
    self._terminal_amp_obs = self.get_amp_obs_for_expert_trans(env_ids)

  def get_amp_obs_for_expert_trans(
    self, env_ids: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Return AMP observation with configurable layout.

    Supported layouts:
    - 36D: [joint_pos_rel(12), joint_vel_rel(12), foot_pos_b(12)]
    - 37D: 36D + [root_z(1)]
    - 43D: 36D + [root_lin_vel_b(3), root_ang_vel_b(3), root_z(1)]

    If ``env_ids`` is provided, only those environments are processed. With
    terminal capture enabled, the AMP runner's request for the latest reset
    IDs returns their pre-reset samples. An unindexed read always returns the
    current state, including the new episode's start state after a reset.
    """
    if (
      env_ids is not None
      and self._terminal_amp_obs is not None
      and (env_ids is self.reset_env_ids or torch.equal(env_ids, self.reset_env_ids))
    ):
      return self._terminal_amp_obs

    if self._amp_observation_provider is not None:
      return self._amp_observation_provider(env_ids)

    # Robot state source in simulator.
    # All tensors below are read directly from the latest physics state.
    asset = self.unwrapped.scene["robot"]

    if env_ids is None:
      env_ids = torch.arange(self.num_envs, device=self.device)

    joint_ids = self._get_amp_joint_ids(asset)
    site_ids = self._get_amp_site_ids(asset)

    # 1) Joint position feature (12D): relative to robot default posture.
    #    This is the same semantic convention used by legacy AMP settings.
    joint_pos_rel = (
      asset.data.joint_pos[env_ids][:, joint_ids]
      - asset.data.default_joint_pos[env_ids][:, joint_ids]
    )
    # 2) Joint velocity feature (12D): relative to default joint velocity.
    joint_vel_rel = (
      asset.data.joint_vel[env_ids][:, joint_ids]
      - asset.data.default_joint_vel[env_ids][:, joint_ids]
    )

    # 3) Foot position feature (12D): convert world-frame site positions
    #    into base/body frame to match expert data layout "foot_xyz_base".
    feet_pos_w = asset.data.site_pos_w[env_ids][:, site_ids, :]
    root_pos_w = asset.data.root_link_pos_w[env_ids].unsqueeze(1)
    feet_pos_root_w = feet_pos_w - root_pos_w

    root_quat = asset.data.root_link_quat_w[env_ids]
    feet_pos_b = quat_apply_inverse(
      root_quat.unsqueeze(1).expand(-1, feet_pos_root_w.shape[1], -1).reshape(-1, 4),
      feet_pos_root_w.reshape(-1, 3),
    ).reshape(env_ids.shape[0], len(site_ids), 3)

    base_obs = torch.cat(
      [joint_pos_rel, joint_vel_rel, feet_pos_b.flatten(start_dim=1)],
      dim=-1,
    )
    # Dispatch to layout-specific builder (36D legacy, 37D root_z-only, or 43D extended).
    return self._build_amp_obs(env_ids=env_ids, base_obs=base_obs, asset=asset)

  def set_amp_obs_dim(self, obs_dim: int) -> None:
    # Runtime registration API used by AMP runner.
    # This keeps env-side AMP observation layout strictly aligned with
    # loader/discriminator expected dimension from config.
    obs_dim = int(obs_dim)
    if obs_dim not in self._AMP_OBS_REGISTRY:
      raise ValueError(
        f"Unsupported AMP obs dim {obs_dim}. Supported: {sorted(self._AMP_OBS_REGISTRY.keys())}."
      )
    self.amp_obs_dim = obs_dim

  def _build_amp_obs(self, env_ids: torch.Tensor, base_obs: torch.Tensor, asset) -> torch.Tensor:
    method_name = self._AMP_OBS_REGISTRY.get(int(self.amp_obs_dim))
    if method_name is None:
      raise ValueError(
        f"Unsupported AMP obs dim {self.amp_obs_dim}. Supported: {sorted(self._AMP_OBS_REGISTRY.keys())}."
      )
    return getattr(self, method_name)(env_ids=env_ids, base_obs=base_obs, asset=asset)

  def _build_amp_obs_36(self, env_ids: torch.Tensor, base_obs: torch.Tensor, asset) -> torch.Tensor:
    # Legacy layout used by existing checkpoints/datasets:
    # [joint_pos_rel(12), joint_vel_rel(12), foot_pos_b(12)]
    return base_obs

  def _build_amp_obs_37(self, env_ids: torch.Tensor, base_obs: torch.Tensor, asset) -> torch.Tensor:
    # 37D layout = legacy 36D + root_z(1), where root_z is spawn-ground-relative.
    root_pos_z = asset.data.root_link_pos_w[env_ids, 2]

    if hasattr(self.unwrapped.scene, "env_origins") and self.unwrapped.scene.env_origins is not None:
      root_z = (root_pos_z - self.unwrapped.scene.env_origins[env_ids, 2]).unsqueeze(-1)
    else:
      root_z = root_pos_z.unsqueeze(-1)

    return torch.cat([base_obs, root_z], dim=-1)

  def _build_amp_obs_43(self, env_ids: torch.Tensor, base_obs: torch.Tensor, asset) -> torch.Tensor:
    # Extended layout appends 7 root-level features to legacy 36D.
    # 4) Root linear velocity in body frame (3D).
    root_lin_vel_b = asset.data.root_link_lin_vel_b[env_ids]
    # 5) Root angular velocity in body frame (3D).
    root_ang_vel_b = asset.data.root_link_ang_vel_b[env_ids]

    # 6) Root height term root_z (1D), terrain-relative.
    #    Uses ray_base sensor (real-time terrain height under base) instead of
    #    fixed env_origin. This keeps root_z stable on stairs/slopes where the
    #    robot climbs and env_origin (spawn point) becomes stale.
    root_pos_z = asset.data.root_link_pos_w[env_ids, 2]
    try:
      ray_base = self.unwrapped.scene["ray_base"]
      hit_z = ray_base.data.hit_pos_w[env_ids, 0, 2]
      root_z = (root_pos_z - hit_z).unsqueeze(-1)
    except (KeyError, TypeError):
      if hasattr(self.unwrapped.scene, "env_origins") and self.unwrapped.scene.env_origins is not None:
        root_z = (root_pos_z - self.unwrapped.scene.env_origins[env_ids, 2]).unsqueeze(-1)
      else:
        root_z = root_pos_z.unsqueeze(-1)

    return torch.cat(
      [
        # 36D base part.
        base_obs,
        # +7D extended root-related part.
        root_lin_vel_b,
        root_ang_vel_b,
        root_z,
      ],
      dim=-1,
    )

  # Private methods.

  def _get_amp_joint_ids(self, asset) -> torch.Tensor:
    if self._amp_joint_ids is not None:
      return self._amp_joint_ids

    joint_names = list(asset.joint_names)
    preferred_patterns = [
      r"^FR_.*hip.*",
      r"^FR_.*thigh.*",
      r"^FR_.*calf.*",
      r"^FL_.*hip.*",
      r"^FL_.*thigh.*",
      r"^FL_.*calf.*",
      r"^RR_.*hip.*",
      r"^RR_.*thigh.*",
      r"^RR_.*calf.*",
      r"^RL_.*hip.*",
      r"^RL_.*thigh.*",
      r"^RL_.*calf.*",
    ]

    import re

    selected: list[int] = []
    for pattern in preferred_patterns:
      for idx, name in enumerate(joint_names):
        if re.search(pattern, name):
          selected.append(idx)
          break

    if len(selected) != 12:
      if len(joint_names) == 12:
        selected = list(range(12))
      else:
        raise ValueError(
          "AMP requires exactly 12 leg joints (FR/FL/RR/RL x hip/thigh/calf). "
          f"Resolved {len(selected)} AMP joints from robot joints: {joint_names}"
        )

    self._amp_joint_ids = torch.tensor(selected, dtype=torch.long, device=self.device)
    return self._amp_joint_ids

  def _get_amp_site_ids(self, asset) -> torch.Tensor:
    if self._amp_site_ids is not None:
      return self._amp_site_ids

    candidate_site_names = None
    reward_cfg = self.cfg.rewards.get("foot_clearance") if hasattr(self.cfg, "rewards") else None
    if reward_cfg is not None:
      asset_cfg = reward_cfg.params.get("asset_cfg")
      if asset_cfg is not None:
        candidate_site_names = getattr(asset_cfg, "site_names", None)

    site_names = list(asset.site_names)
    if candidate_site_names:
      name_to_id = {name: i for i, name in enumerate(site_names)}
      selected = [name_to_id[name] for name in candidate_site_names if name in name_to_id]
    else:
      selected = []

    if len(selected) != 4:
      import re

      selected = [
        idx
        for idx, name in enumerate(site_names)
        if re.search(r"FR|FL|RR|RL|front|rear|foot", name, re.IGNORECASE)
      ][:4]

    if len(selected) != 4:
      raise ValueError(
        "AMP requires exactly 4 foot sites for end-effector positions. "
        f"Resolved {len(selected)} from site names: {site_names}"
      )

    self._amp_site_ids = torch.tensor(selected, dtype=torch.long, device=self.device)
    return self._amp_site_ids

  def _modify_action_space(self) -> None:
    if self.clip_actions is None:
      return

    from mjlab.utils.spaces import Box, batch_space

    self.unwrapped.single_action_space = Box(
      shape=(self.num_actions,), low=-self.clip_actions, high=self.clip_actions
    )
    self.unwrapped.action_space = batch_space(
      self.unwrapped.single_action_space, self.num_envs
    )
