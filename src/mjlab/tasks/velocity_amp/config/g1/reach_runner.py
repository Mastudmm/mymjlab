"""AMP runner for G1 palm offset tracking with whole-body expert motions."""

from dataclasses import dataclass

from rsl_rl.models.discriminator import Discriminator
from rsl_rl.utils import Normalizer, resolve_callable
from rsl_rl.utils.logger import Logger

from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from mjlab.tasks.velocity_amp.rl import VelocityAmpOnPolicyRunner

from .reach_expert import ResetFromG1Expert
from .rl_cfg import unitree_g1_amp_runner_cfg


@dataclass
class G1ReachRunnerCfg(RslRlOnPolicyRunnerCfg):
  amp_reward_coef: float = 0.3
  amp_discr_hidden_dims: tuple[int, ...] = (1024, 512)
  amp_task_reward_lerp: float = 0.75


def unitree_g1_sparse_reach_runner_cfg() -> G1ReachRunnerCfg:
  base = unitree_g1_amp_runner_cfg()
  return G1ReachRunnerCfg(
    class_name="G1ReachOnPolicyRunner",
    actor=base.actor,
    critic=base.critic,
    algorithm=base.algorithm,
    experiment_name="g1_sparse_left_hand_reach_amp",
    obs_groups={"actor": ("actor", "palm_goal"), "critic": ("critic", "palm_goal")},
    save_interval=base.save_interval,
    num_steps_per_env=base.num_steps_per_env,
    max_iterations=base.max_iterations,
  )


class G1ReachOnPolicyRunner(VelocityAmpOnPolicyRunner):
  def __init__(
    self,
    env: RslRlVecEnvWrapper,
    train_cfg: dict,
    log_dir: str | None = None,
    device: str = "cpu",
  ):
    self.env = env
    self.cfg = train_cfg
    self.device = device
    self._configure_multi_gpu()

    # The reset term owns this library. Both AMP and reset use the same states.
    expert = env.unwrapped.event_manager.get_term_cfg("reset_from_expert").func
    if not isinstance(expert, ResetFromG1Expert):
      raise TypeError("G1 reach requires the LaFAN reset event.")
    amp_dim = expert.amp.shape[-1]
    env.set_amp_observation_provider(expert.policy_amp, amp_dim)
    env.set_terminal_amp_capture(True)
    env.amp_enabled = True
    live_amp = env.get_amp_obs_for_expert_trans()
    if live_amp.shape != (env.num_envs, amp_dim) or not live_amp.isfinite().all():
      raise ValueError("Live G1 AMP observations must match the expert layout.")

    discriminator = Discriminator(
      amp_dim * 2,
      train_cfg["amp_reward_coef"],
      train_cfg["amp_discr_hidden_dims"],
      device,
      train_cfg["amp_task_reward_lerp"],
    )
    algorithm = resolve_callable(train_cfg["algorithm"]["class_name"])
    self.alg = algorithm.construct_algorithm(
      env.get_observations(),
      env,
      self.cfg,
      device,
      discriminator,
      expert,
      Normalizer(amp_dim),
    )
    self.logger = Logger(
      log_dir=log_dir,
      cfg=self.cfg,
      env_cfg=env.cfg,
      num_envs=env.num_envs,
      is_distributed=self.is_distributed,
      gpu_world_size=self.gpu_world_size,
      gpu_global_rank=self.gpu_global_rank,
      device=device,
    )
    self.current_learning_iteration = 0
