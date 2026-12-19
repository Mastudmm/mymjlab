"""Regression tests for the V25 flat-to-parkour schedule."""

from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.parkour_vision.config.go1.v25_cfg import (
  V25_FLAT_TASK,
  V25_PARKOUR_TASK,
  V25D_FLAT_TASK,
  V25D_PARKOUR_TASK,
  V26_FLAT_TASK,
  V26_PARKOUR_TASK,
)
from mjlab.tasks.parkour_vision.config.go1.v27a_cfg import (
  V27A_FLAT_TASK,
  V27A_PARKOUR_TASK,
  forward_profile,
)
from mjlab.tasks.parkour_vision.config.go1.v27b_cfg import (
  V27B_FLAT_TASK,
  V27B_PARKOUR_TASK,
)
from mjlab.tasks.parkour_vision.mdp.curriculums import terrain_levels_by_pass_rate
from mjlab.tasks.parkour_vision.mdp.v25d_rewards import speed_score
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.terrains.terrain_generator import resolve_curriculum_column_names


@contextmanager
def _runner(task: str, log_dir: Path):
  cfg = load_env_cfg(task)
  cfg.seed = 7
  cfg.scene.num_envs = 5
  agent = asdict(load_rl_cfg(task))
  agent["flat_warmup_iterations"] = 1
  agent["amp_num_preload_transitions"] = 128
  agent["num_steps_per_env"] = 2
  agent["algorithm"].update(num_learning_epochs=1, num_mini_batches=1)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"))
  runner_cls = load_runner_cls(task)
  assert runner_cls is not None
  try:
    yield runner_cls(env, agent, str(log_dir), "cpu")
  finally:
    env.close()


def test_v25_production_schedule():
  flat = load_env_cfg(V25_FLAT_TASK)
  parkour = load_env_cfg(V25_PARKOUR_TASK)
  assert flat.scene.terrain.terrain_type == "plane"
  assert flat.scene.terrain.terrain_generator is None
  assert flat.commands["twist"].ranges.lin_vel_x == (0.0, 1.5)
  assert flat.rewards["flat_spawn_collision"].weight == -25.0
  assert parkour.rewards["flat_spawn_collision"].weight == -25.0
  assert parkour.commands["twist"].ranges.lin_vel_x == (0.2, 0.8)
  assert parkour.scene.terrain.spawn_terrain_names is None
  assert resolve_curriculum_column_names(parkour.scene.terrain.terrain_generator) == [
    "platforms",
    "platforms",
    "crawl",
    "pyramid_stairs",
    "pyramid_stairs_inv",
  ]
  flat_agent = load_rl_cfg(V25_FLAT_TASK)
  parkour_agent = load_rl_cfg(V25_PARKOUR_TASK)
  assert flat_agent.flat_warmup_iterations == flat_agent.max_iterations == 200
  assert parkour_agent.max_iterations == 4800
  assert not flat_agent.resume
  assert asdict(flat_agent.actor) == asdict(parkour_agent.actor)
  assert asdict(flat_agent.critic) == asdict(parkour_agent.critic)


def test_v25d_tracking():
  v = torch.tensor([[0.2, 0], [0.8, 0], [0, 0], [1, 0], [1, 0], [0, 1], [0, 0]])
  c = torch.tensor([[0.2, 0], [0.8, 0]] + [[0.25, 0]] * 4 + [[0, 0]])
  wall = torch.tensor([True, False, True, True, False, True, True])
  scores = speed_score(v, c, wall)
  assert scores.tolist() == pytest.approx([1, 1, 0, 0.960789, 0.105399, 0, 1], abs=1e-5)


def test_v25d_progress_and_bonus():
  cfg = load_env_cfg(V25D_PARKOUR_TASK)
  assert cfg.curriculum["command_vel"].params["unit_peak"]
  assert (
    load_env_cfg(V25_PARKOUR_TASK).rewards["reward_point_bonus"].params["bonus_value"]
    == 100
  )
  cfg.scene.num_envs = 5
  env = ManagerBasedRlEnv(cfg, device="cpu")
  try:
    env.reset()
    reward = env.reward_manager
    bonus = reward.get_term_cfg("reward_point_bonus")
    assert bonus.weight and bonus.params["bonus_value"] == 0
    assert hasattr(bonus.func, "claimed")
    names = reward.active_terms
    for name in ("upright", "pose", "air_time", "track_angular_velocity"):
      assert names.index("track_linear_velocity") < names.index(name)
    tracker = reward.get_term_cfg("track_linear_velocity").func
    active = tracker.route[env.scene.terrain.terrain_types]
    assert active.tolist() == [True, True, True, False, False]
    x = torch.zeros(5)
    for step in range(15):
      x[0] = -0.1 if step % 2 else 0.0
      x[1] = 0.02 * step
      tracker.update_progress(x, active, 0.1, 0.05, 0.8, 0.4)
      if step == 10:
        assert tracker.credit[0].item() == pytest.approx(0.5, abs=1e-5)
    assert tracker.credit.tolist() == [0, 1, 0, 1, 1]
    tracker.reset(torch.tensor([2]))
    assert tracker.credit.tolist() == [0, 1, 1, 1, 1]
    x[0] = 0.06
    tracker.update_progress(x, active, 0.1, 0.05, 0.8, 0.4)
    assert tracker.credit.tolist() == [1] * 5
  finally:
    env.close()


@pytest.mark.parametrize(
  "flat_task,parkour_task",
  [
    (V25_FLAT_TASK, V25_PARKOUR_TASK),
    (V25D_FLAT_TASK, V25D_PARKOUR_TASK),
    (V26_FLAT_TASK, V26_PARKOUR_TASK),
    (V27A_FLAT_TASK, V27A_PARKOUR_TASK),
    (V27B_FLAT_TASK, V27B_PARKOUR_TASK),
  ],
)
def test_v25_real_amp_handoff_and_resume(
  tmp_path, monkeypatch, flat_task, parkour_task
):
  # Keep the test focused on the actual rollout, optimizer and checkpoint chain.
  monkeypatch.setattr(
    "mjlab.tasks.parkour_vision.rl.runner._export_parkour_policy", lambda *_: None
  )
  flat_dir, parkour_dir = tmp_path / "flat", tmp_path / "parkour"
  with _runner(flat_task, flat_dir) as runner:
    with pytest.raises(ValueError, match="must stop"):
      runner.learn(2)
    runner.learn(1)
    assert runner.current_learning_iteration == 0

  with _runner(parkour_task, parkour_dir) as runner:
    with pytest.raises(ValueError, match="completed"):
      runner.learn(1)
    runner.load(str(flat_dir / "model_0.pt"))
    env = runner.env.unwrapped
    terrain = env.scene.terrain
    command = env.command_manager.get_term("twist")
    assert terrain.terrain_levels.tolist() == [0] * 5
    assert terrain.terrain_types.tolist() == list(range(5))
    # Disjoint ranges catch accidental aliasing of the two speed tensors.
    command.cfg.ranges.lin_vel_x = (0.6, 0.8)
    runner.env.reset()
    assert (command.speed[:3] >= 0.6).all()
    assert (command.speed[3:] <= 0.5).all()
    command.cfg.ranges.lin_vel_x = (0.2, 0.8)
    runner.env.reset()
    assert not command.is_standing_env.any()
    runner.learn(1)
    assert runner.current_learning_iteration == 1
    terrain.terrain_levels[0] = 2
    terrain.terrain_levels[1] = 0
    # Neither column is promoted with no completed updates in the reset set.
    env.episode_length_buf.zero_()
    stats = terrain_levels_by_pass_rate(env, torch.tensor([2]))
    assert stats["mean_level"].item() == pytest.approx(0.4)
    env.episode_length_buf[2] = 1
    stats = terrain_levels_by_pass_rate(env, torch.tensor([2]))
    assert stats["level/platforms"].item() == 1.0
    command.cfg.ranges.lin_vel_x = (0.2, 1.0)
    command.cfg.waypoint_timeout = 8.0
    runner.save(str(parkour_dir / "model_1.pt"))

  with _runner(parkour_task, tmp_path / "continuation") as runner:
    runner.load(str(parkour_dir / "model_1.pt"))
    env = runner.env.unwrapped
    terrain = env.scene.terrain
    command = env.command_manager.get_term("twist")
    assert terrain.terrain_levels.tolist() == [2, 0, 0, 0, 0]
    torch.testing.assert_close(
      env.scene.env_origins,
      terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types],
    )
    assert command.cfg.ranges.lin_vel_x == (0.2, 1.0)
    assert command.cfg.waypoint_timeout == 8.0
    runner.learn(1)
    assert runner.current_learning_iteration == 2


def test_v26_exits_and_isolation():
  from mjlab.tasks.parkour_vision.mdp.curriculums import crossed_fraction

  pos = torch.tensor([[1, 0], [4, 0], [7, 0], [7, 1], [7, 0]])
  failed = torch.tensor([False, False, False, False, True])
  result = crossed_fraction(pos, torch.tensor([[3, 0]]), torch.tensor([[6, 0]]), failed)
  assert result.tolist() == [0, 0.5, 1, 0, 0.5]
  cfg = load_env_cfg(V26_PARKOUR_TASK)
  assert cfg.curriculum["terrain_levels"].params["obstacle_crossings"]
  assert cfg.scene.terrain.terrain_generator.num_rows == 20
  assert load_env_cfg(V25D_PARKOUR_TASK).scene.terrain.terrain_generator.num_rows == 10


def test_v26_generated_routes(tmp_path):
  with _runner(V26_PARKOUR_TASK, tmp_path) as runner:
    env = runner.env.unwrapped
    t = env.scene.terrain
    ids = torch.arange(3)
    t.terrain_levels[ids] = 3
    points = t.reward_points[3, ids]
    assert t.reward_counts[3, ids].tolist() == [7, 7, 5]
    assert (t.reward_points[1:, :2, 2, 2] > t.reward_points[:-1, :2, 2, 2]).all()
    # Approach only, first wall exit, second crawl exit.
    data = env.scene["robot"].data
    target = points[ids, [1, 3, 3]]
    data.data.xpos[ids, data.indexing.root_body_id] = target
    torch.testing.assert_close(data.root_link_pos_w[ids], target)
    env.episode_length_buf[ids] = 100
    terrain_levels_by_pass_rate(env, ids, obstacle_crossings=True)
    assert t.terrain_levels[ids].tolist() == [2, 3, 4]


def test_v27a_critic_geometry(tmp_path):
  for flat, task, old in [
    (True, V27A_FLAT_TASK, V26_FLAT_TASK),
    (False, V27A_PARKOUR_TASK, V26_PARKOUR_TASK),
  ]:
    cfg = load_env_cfg(task)
    assert list(cfg.observations["actor"].terms) == list(
      load_env_cfg(old).observations["actor"].terms
    )
    assert "forward_profile" not in load_env_cfg(old).observations["critic"].terms
    with _runner(task, tmp_path / str(flat)) as runner:
      env = runner.env.unwrapped
      t = env.scene.terrain
      if not flat:
        t.terrain_levels.fill_(12)
        t.env_origins[:] = t.terrain_origins[t.terrain_levels, t.terrain_types]
      # Move 1 m into each obstacle approach so the first bar enters the grid.
      pose = torch.zeros(5, 7)
      pose[:, :3] = t.env_origins
      pose[:, 2] += 0.32
      pose[:, 3] = 1.0
      if not flat:
        pose[:3, 0] += 1.0
      env.scene["robot"].write_root_link_pose_to_sim(pose)
      env.sim.forward()
      env.scene.update(dt=0.0)
      env.sim.sense()
      torch.testing.assert_close(env.scene["critic_forward"].data.pos_w, pose[:, :3])
      params = cfg.observations["critic"].terms["forward_profile"].params
      profile = forward_profile(env, **params)
      assert profile.shape == (5, 294) and torch.isfinite(profile).all()
      ground, ceiling = profile.chunk(2, dim=-1)
      if flat:
        assert not ceiling.any()
        torch.testing.assert_close(ground, torch.full_like(ground, -0.32))
      else:
        torch.testing.assert_close(
          ground[:2].amax(1) + 0.32, t.reward_points[12, :2, 2, 2], atol=1e-5, rtol=0
        )
        assert 0.319 < ceiling[2].max() < 0.331
        assert not ceiling[[0, 1, 3, 4]].any()
        torch.testing.assert_close(ground[2], torch.full_like(ground[2], -0.32))
        assert (ground[3:].amax(1) - ground[3:].amin(1) > 0.05).all()


def test_v27b_stairs_follow_heading(tmp_path):
  old = load_env_cfg(V27A_PARKOUR_TASK)
  assert "directional_stairs" not in old.rewards["track_linear_velocity"].params
  assert "directional_stairs" not in old.curriculum["terrain_levels"].params
  with _runner(V27B_PARKOUR_TASK, tmp_path) as runner:
    env = runner.env.unwrapped
    env.reset()
    t = env.scene.terrain
    ids = torch.tensor([3, 4])
    data = env.scene["robot"].data
    command = env.command_manager.get_term("twist")
    command.heading_target[ids] = torch.tensor([torch.pi / 2, torch.pi])
    command.speed[ids] = 0.4
    cfg = env.reward_manager.get_term_cfg("track_linear_velocity")
    assert cfg.params["directional_stairs"]
    assert env.cfg.curriculum["terrain_levels"].params["directional_stairs"]
    tracker = cfg.func
    # Positive Y and negative X are both valid forward directions.
    direction = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
    torch.testing.assert_close(command.heading_direction_w[ids], direction)

    def place(xy):
      pos = t.env_origins[ids].clone()
      pos[:, :2] += xy
      data.data.xpos[ids, data.indexing.root_body_id] = pos

    place(torch.zeros_like(direction))
    # Set the world-frame twist at the root with no angular contribution.
    # Both robots initially move along world X, across or against the target.
    root = data.indexing.root_body_id
    data.data.cvel[ids, root] = 0
    data.data.cvel[ids, root, 3] = 0.4
    across = tracker(env, **cfg.params)
    torch.testing.assert_close(across[ids], torch.zeros(2))
    data.data.cvel[ids, root, 3:5] = 0.4 * direction
    along = tracker(env, **cfg.params)
    torch.testing.assert_close(along[ids], torch.ones(2))
    place(torch.tensor([[0.2, 0.0], [-0.2, 0.0]]))
    tracker.elapsed[ids] = 1.3
    tracker(env, **cfg.params)
    assert tracker.credit[ids].tolist() == [0, 1]
    place(direction * 0.25)
    tracker(env, **cfg.params)
    assert tracker.credit[ids].tolist() == [1, 1]
    env.episode_length_buf[ids] = 100
    t.terrain_levels[ids] = 3
    place(torch.tensor([[3.0, 0.0], [-3.0, 0.0]]))
    env.termination_manager.get_term("out_of_bounds")[4] = True
    terrain_levels_by_pass_rate(env, ids, directional_stairs=True)
    assert t.terrain_levels[ids].tolist() == [2, 4]
    place(direction * torch.tensor([[2.0], [3.0]]))
    env.termination_manager.get_term("illegal_contact")[4] = True
    terrain_levels_by_pass_rate(env, ids, directional_stairs=True)
    assert t.terrain_levels[ids].tolist() == [2, 3]
