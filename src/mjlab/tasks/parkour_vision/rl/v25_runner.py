"""Keep V25's PPO update numbers and terrain progress across process boundaries."""

import torch

from mjlab.tasks.parkour_vision.mdp.waypoint_command import WaypointVelocityCommand
from mjlab.tasks.parkour_vision.rl.runner import ParkourAmpOnPolicyRunner


class ParkourV25AmpOnPolicyRunner(ParkourAmpOnPolicyRunner):
  _next_iteration = 0

  @property
  def _flat(self) -> bool:
    terrain = self.env.unwrapped.scene.terrain
    assert terrain is not None
    return terrain.cfg.terrain_type == "plane"

  def learn(
    self, num_learning_iterations: int, init_at_random_ep_len: bool = False
  ) -> None:
    start = self._next_iteration
    stop = start + num_learning_iterations
    warmup = self.cfg["flat_warmup_iterations"]
    if num_learning_iterations <= 0 or warmup <= 0:
      raise ValueError("V25 needs at least one warmup and one requested PPO update.")
    if self._flat and stop > warmup:
      raise ValueError(f"V25 flat training must stop after update {warmup - 1}.")
    if not self._flat and start < warmup:
      raise ValueError(f"V25 parkour requires a completed {warmup}-update warmup.")

    env = self.env.unwrapped
    phase = "flat" if self._flat else "parkour"
    print(f"[INFO] V25 {phase}: PPO updates {start} through {stop - 1}.")
    if not self._flat:
      terrain = env.scene.terrain
      assert terrain is not None and terrain.terrain_origins is not None
      counts = torch.bincount(
        terrain.terrain_types, minlength=terrain.terrain_origins.shape[1]
      ).tolist()
      print(f"[INFO] V25 environments by terrain column: {counts}.")
    self.current_learning_iteration = start
    # Measure a full episode on each new terrain when switching or restarting.
    super().learn(num_learning_iterations, init_at_random_ep_len and start == 0)
    self._next_iteration = self.current_learning_iteration + 1

  def save(self, path: str, infos: dict | None = None) -> None:
    env = self.env.unwrapped
    state = {
      "flat": self._flat,
      "flat_warmup_iterations": self.cfg["flat_warmup_iterations"],
      "seed": env.cfg.seed,
      "num_envs": env.num_envs,
    }
    if not self._flat:
      terrain = env.scene.terrain
      command = env.command_manager.get_term("twist")
      assert terrain is not None and isinstance(command, WaypointVelocityCommand)
      state.update(
        terrain_levels=terrain.terrain_levels.cpu(),
        terrain_types=terrain.terrain_types.cpu(),
        lin_vel_x=command.cfg.ranges.lin_vel_x,
        waypoint_timeout=command.cfg.waypoint_timeout,
      )
    super().save(path, {**(infos or {}), "parkour_v25": state})

  def load(
    self,
    path: str,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict | None:
    infos = super().load(path, load_cfg, strict, map_location)
    if load_cfg is not None and not load_cfg.get("iteration"):
      # Play only loads actor weights and may evaluate either phase on any terrain.
      return infos

    env = self.env.unwrapped
    state = (infos or {}).get("parkour_v25")
    warmup = self.cfg["flat_warmup_iterations"]
    if state is None or state["flat_warmup_iterations"] != warmup:
      raise ValueError("V25 training requires a checkpoint from the same V25 schedule.")
    if state["num_envs"] != env.num_envs or state["seed"] != env.cfg.seed:
      raise ValueError(
        "V25 training continuation requires the same seed and env count."
      )

    # The AMP runner stores the last completed update, not the next update.
    start = self.current_learning_iteration + 1
    if self._flat and not state["flat"]:
      raise ValueError("V25 cannot continue parkour training on the warmup task.")
    if not self._flat and state["flat"] and start != warmup:
      raise ValueError(f"V25 must switch terrain after exactly {warmup} flat updates.")

    if not state["flat"]:
      terrain = env.scene.terrain
      command = env.command_manager.get_term("twist")
      assert terrain is not None and isinstance(command, WaypointVelocityCommand)
      assert terrain.terrain_origins is not None and terrain.env_origins is not None
      terrain.terrain_levels.copy_(state["terrain_levels"])
      terrain.terrain_types.copy_(state["terrain_types"])
      terrain.env_origins[:] = terrain.terrain_origins[
        terrain.terrain_levels, terrain.terrain_types
      ]
      command.cfg.ranges.lin_vel_x = state["lin_vel_x"]
      command.cfg.waypoint_timeout = state["waypoint_timeout"]
      # Reload the robot poses and commands on the restored curriculum rows.
      env.episode_length_buf.zero_()
      self.env.reset()
    if load_cfg is None or load_cfg.get("optimizer"):
      self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
    self._next_iteration = start
    return infos
