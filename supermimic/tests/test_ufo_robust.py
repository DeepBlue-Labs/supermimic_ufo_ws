"""Check UFO source semantics at the real/learned-simulator boundary."""

from types import SimpleNamespace

import torch

from supermimic.representations import GenCoordRepresentation
from supermimic.sim_context import (
  SimContext,
  UfoDefaultPositionSpec,
  UfoLinkMassSpec,
)
from supermimic.tasks.env_cfgs import gencoord_env_cfg, ufo_gencoord_env_cfg
from supermimic.tasks.ufo_robust import (
  GroundAlignedMotionCommandCfg,
  UfoJointPositionAction,
  UfoPenaltyCurriculum,
  ground_height_offset,
  initial_state_noise_curriculum,
  randomize_default_position,
  startup_joint_velocity_penalty,
  ufo_robust_env_cfg,
)
from supermimic.utils.tracking_reward import motion_start_mask, tracking_reward


def test_source_defaults_and_existing_tasks_are_isolated():
  cfg = ufo_robust_env_cfg()
  assert isinstance(cfg.commands["motion"], GroundAlignedMotionCommandCfg)
  assert cfg.events["push_robot"].interval_range_s == (1.0, 3.0)
  assert cfg.events["push_robot"].params["velocity_range"]["yaw"] == (-0.5, 0.5)
  assert cfg.events["ufo_link_mass"].params["ranges"] == (0.95, 1.05)
  assert cfg.events["ufo_friction"].params["ranges"] == (0.5, 1.25)
  assert cfg.events["ufo_default_pos"].mode == "reset"
  assert cfg.rewards["joint_limit"].weight == -10.0
  # SuperMimic's dense tracking objective must use UFO's FB/TeCH auxiliary
  # action-rate scale, not the stronger standalone environment task scale.
  assert cfg.rewards["action_rate_l2"].weight == -0.1
  assert cfg.rewards["motion_joint_pos"].weight == 1.0
  assert cfg.rewards["motion_joint_pos"].params["std"] == 0.15
  assert cfg.rewards["motion_joint_vel"].weight == 0.5
  assert cfg.rewards["motion_joint_vel"].params["std"] == 0.5
  assert cfg.rewards["startup_joint_velocity"].weight == -2.0
  assert cfg.scene.entities["robot"].articulation.soft_joint_pos_limit_factor == 0.95
  play_cfg = ufo_robust_env_cfg(play=True)
  assert "push_robot" in play_cfg.events
  assert play_cfg.commands["motion"].joint_position_range == (-0.1, 0.1)
  assert play_cfg.commands["motion"].velocity_range["yaw"] == (-0.78, 0.78)
  for original in (gencoord_env_cfg(), ufo_gencoord_env_cfg()):
    assert "ufo_link_mass" not in original.events
    assert original.rewards["action_rate_l2"].weight == -0.1
    assert original.rewards["joint_limit"].weight == -2.0
    assert "startup_joint_velocity" not in original.rewards


def test_ground_alignment_uses_stance_foot_and_rejects_large_corrections():
  # The raised foot must not move a grounded clip upward. A bad capture that
  # would require more than the configured correction is clamped.
  heights = torch.tensor(
    [[0.050, 0.120], [0.051, 0.115], [0.049, 0.110], [0.052, 0.105]]
  )
  torch.testing.assert_close(
    ground_height_offset(heights, target_height=0.03, max_correction=0.05),
    torch.tensor(-0.02),
  )
  torch.testing.assert_close(
    ground_height_offset(heights + 1.0, target_height=0.03, max_correction=0.05),
    torch.tensor(-0.05),
  )


def test_action_history_seed_holds_only_reset_environments():
  term = object.__new__(UfoJointPositionAction)
  term._target_ids = torch.tensor([2, 0])
  term._scale = 0.5
  term._offset = torch.tensor([[0.1, 0.2], [0.1, 0.2], [0.1, 0.2]])
  term._raw_actions = torch.full((3, 2), 9.0)
  term._processed_actions = torch.full((3, 2), 8.0)
  term.default_dof_pos_offset = torch.tensor(
    [[0.01, 0.02, 0.03], [0.04, 0.05, 0.06], [0.07, 0.08, 0.09]]
  )
  manager = SimpleNamespace(
    _action=torch.full((3, 2), 7.0),
    _prev_action=torch.full((3, 2), 6.0),
    _prev_prev_action=torch.full((3, 2), 5.0),
  )
  term._env = SimpleNamespace(action_manager=manager)
  term._entity = SimpleNamespace(
    data=SimpleNamespace(
      joint_pos=torch.tensor([[0.0, 0.1, 0.2], [0.3, 0.4, 0.5], [0.6, 0.7, 0.8]]),
      encoder_bias=torch.tensor([[0.0, 0.0, 0.0], [0.01, 0.0, -0.02], [0.0, 0.0, 0.0]]),
    )
  )

  term.seed_hold_action_history(torch.tensor([1]))

  expected = torch.tensor([[0.64, 0.14]])
  torch.testing.assert_close(term._raw_actions[1:2], expected)
  torch.testing.assert_close(
    term._processed_actions[1:2], expected * 0.5 + term._offset[1:2]
  )
  torch.testing.assert_close(manager._action[1:2], expected)
  torch.testing.assert_close(manager._prev_action[1:2], expected)
  torch.testing.assert_close(manager._prev_prev_action[1:2], expected)
  torch.testing.assert_close(term._raw_actions[[0, 2]], torch.full((2, 2), 9.0))
  torch.testing.assert_close(manager._action[[0, 2]], torch.full((2, 2), 7.0))


def test_offset_changes_physical_target_but_keeps_nominal_export_offset():
  term = object.__new__(UfoJointPositionAction)
  term._target_ids = torch.tensor([2, 0])
  term._processed_actions = torch.tensor([[0.6, -0.3]])
  term._offset = torch.tensor([[0.1, 0.2]])
  term.default_dof_pos_offset = torch.tensor([[0.01, 0.02, -0.02]])
  recorded = []
  term._entity = SimpleNamespace(
    data=SimpleNamespace(encoder_bias=torch.zeros(1, 3)),
    set_joint_position_target=lambda target, **kwargs: recorded.append(target),
  )
  term.apply_actions()
  torch.testing.assert_close(recorded[0], torch.tensor([[0.58, -0.29]]))
  torch.testing.assert_close(term.offset, torch.tensor([[0.1, 0.2]]))


def test_reset_offsets_resample_only_requested_environments():
  term = SimpleNamespace(default_dof_pos_offset=torch.zeros(3, 29))
  env = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda _: term))
  randomize_default_position(env, torch.tensor([1]), (0.02, 0.02))
  torch.testing.assert_close(term.default_dof_pos_offset[1], torch.full((29,), 0.02))
  assert term.default_dof_pos_offset[[0, 2]].count_nonzero() == 0


def test_mass_context_uses_global_body_ids_and_handles_massless_bodies():
  spec = UfoLinkMassSpec()
  env = SimpleNamespace(
    scene={
      "robot": SimpleNamespace(indexing=SimpleNamespace(body_ids=torch.tensor([2, 4])))
    },
    cfg=SimpleNamespace(
      events={spec.name: SimpleNamespace(params={"ranges": (0.95, 1.05)})}
    ),
    sim=SimpleNamespace(
      get_default_field=lambda _: torch.tensor([9.0, 9.0, 2.0, 9.0, 0.0]),
      model=SimpleNamespace(body_mass=torch.tensor([[9.0, 9.0, 2.1, 9.0, 0.0]])),
    ),
  )
  spec.bind(env)
  torch.testing.assert_close(spec.read(env), torch.tensor([[1.05, 1.0]]))


def test_wm_sensor_uses_same_default_offset_as_real_sensor():
  rep = GenCoordRepresentation(29, torch.zeros(29))
  rep.actor_obs_mode = "proprio"
  spec = UfoDefaultPositionSpec()
  spec.dim = 29
  context = SimContext([spec], [(-0.02, 0.02)] * 29)
  rep._ufo_default_pos = (slice(0, 29), context)
  state = torch.zeros(2, 68)
  state[:, 10:39] = 0.1
  joints = torch.cat([state[:, 10:39], torch.zeros(2, 29)], -1)
  obs = rep.compute_wm_obs(state, torch.zeros(2, 7), joints, torch.ones(2, 29))
  torch.testing.assert_close(obs[:, 6:35], torch.full((2, 29), 0.08))
  assert rep.actor_obs_dim(29, 670, 4) == 1012


def test_initial_state_noise_curriculum_warms_up_then_reaches_full_range():
  motion_cfg = SimpleNamespace(
    pose_range={}, velocity_range={}, joint_position_range=(0.0, 0.0)
  )
  env = SimpleNamespace(
    common_step_counter=0,
    command_manager=SimpleNamespace(get_term=lambda _: SimpleNamespace(cfg=motion_cfg)),
  )
  params = {
    "pose_range": {"x": (-0.05, 0.05), "yaw": (-0.2, 0.2)},
    "velocity_range": {"x": (-0.5, 0.5), "yaw": (-0.78, 0.78)},
    "joint_position_range": (-0.1, 0.1),
    "warmup_steps": 1000,
    "full_steps": 10000,
  }

  initial_state_noise_curriculum(env, None, **params)
  assert motion_cfg.pose_range == {"x": (-0.0, 0.0), "yaw": (-0.0, 0.0)}
  assert motion_cfg.joint_position_range == (-0.0, 0.0)

  env.common_step_counter = 5500
  initial_state_noise_curriculum(env, None, **params)
  assert motion_cfg.pose_range["x"] == (-0.025, 0.025)
  assert motion_cfg.velocity_range["yaw"] == (-0.39, 0.39)
  assert motion_cfg.joint_position_range == (-0.05, 0.05)

  env.common_step_counter = 10000
  initial_state_noise_curriculum(env, None, **params)
  assert motion_cfg.pose_range == params["pose_range"]
  assert motion_cfg.velocity_range == params["velocity_range"]
  assert motion_cfg.joint_position_range == params["joint_position_range"]


def test_startup_velocity_penalty_is_clip_local_and_bounded():
  ends = torch.tensor([4, 9])
  times = torch.tensor([0, 2, 3, 4, 6, 8])
  assert motion_start_mask(ends, times, frames=3).tolist() == [
    True,
    True,
    False,
    True,
    True,
    False,
  ]
  command = SimpleNamespace(
    robot_joint_vel=torch.tensor([[3.0, 4.0], [3.0, 4.0]]),
    joint_vel=torch.zeros(2, 2),
    motion=SimpleNamespace(motion_ends=torch.tensor([4])),
    time_steps=torch.tensor([0, 3]),
  )
  env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: command))
  penalty = startup_joint_velocity_penalty(env, "motion", 1.0, 3)
  assert 0.999 < penalty[0] <= 1.0
  torch.testing.assert_close(penalty[1], torch.tensor(0.0))


def test_penalty_curriculum_matches_ufo_ema_and_is_batch_size_invariant():
  env = SimpleNamespace(
    device="cpu", episode_length_buf=torch.zeros(4, dtype=torch.long)
  )
  event = UfoPenaltyCurriculum(None, env)
  shared_scale = env.ufo_penalty_scale
  event(env, None)
  torch.testing.assert_close(shared_scale, torch.tensor(0.1))
  env.episode_length_buf[:] = 100
  event(env, torch.arange(4))
  torch.testing.assert_close(env.ufo_average_episode_length, torch.tensor(0.04))
  torch.testing.assert_close(shared_scale, torch.tensor(0.1 * (1 - 1e-5) ** 4))
  env.ufo_average_episode_length.fill_(100)
  shared_scale.fill_(0.1)
  event(env, torch.arange(4))
  torch.testing.assert_close(shared_scale, torch.tensor(0.1 * (1 + 1e-5) ** 4))


def test_differentiable_reward_uses_ufo_weights_and_live_curriculum_scale():
  pos = torch.zeros(1, 1, 3)
  quat = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
  aux = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
  action = torch.ones(1, 2, requires_grad=True)
  joints = torch.tensor([[2.0, 0.0, 0.0, 0.0]])
  scale = torch.tensor(0.1)
  reward = tracking_reward(
    aux,
    pos,
    torch.eye(3).reshape(1, 1, 3, 3),
    pos,
    pos,
    joints,
    action,
    torch.zeros_like(action),
    pos,
    quat,
    pos,
    pos,
    torch.tensor([[-1.0, 1.0], [-1.0, 1.0]]),
    0.02,
    -0.5,
    -10.0,
    scale,
  )
  torch.testing.assert_close(reward, torch.tensor([0.02 * (5.0 - 0.1 * 11.0)]))
  reward.sum().backward()
  torch.testing.assert_close(action.grad, torch.full_like(action, -0.002))


def test_differentiable_reward_penalizes_only_startup_joint_velocity_error():
  pos = torch.zeros(2, 1, 3)
  quat = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]).repeat(2, 1, 1)
  aux = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]).repeat(2, 1)
  joint_state = torch.tensor([[0.0, 0.0, 1.0, 0.0]]).repeat(2, 1)
  reward = tracking_reward(
    aux,
    pos,
    torch.eye(3).reshape(1, 1, 3, 3).repeat(2, 1, 1, 1),
    pos,
    pos,
    joint_state,
    torch.zeros(2, 2),
    torch.zeros(2, 2),
    pos,
    quat,
    pos,
    pos,
    torch.tensor([[-1.0, 1.0], [-1.0, 1.0]]),
    0.02,
    target_joint_vel=torch.zeros(2, 2),
    startup_mask=torch.tensor([True, False]),
    startup_joint_velocity_weight=-2.0,
    startup_joint_velocity_std=1.0,
  )
  expected_penalty = -2.0 * (1.0 - torch.exp(torch.tensor(-0.5)))
  torch.testing.assert_close(reward[0] - reward[1], 0.02 * expected_penalty)


def test_differentiable_reward_tracks_joint_pose_and_velocity_for_full_clip():
  pos = torch.zeros(2, 1, 3)
  quat = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]).repeat(2, 1, 1)
  aux = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]).repeat(2, 1)
  joint_state = torch.tensor(
    [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]],
    requires_grad=True,
  )
  reward = tracking_reward(
    aux,
    pos,
    torch.eye(3).reshape(1, 1, 3, 3).repeat(2, 1, 1, 1),
    pos,
    pos,
    joint_state,
    torch.zeros(2, 2),
    torch.zeros(2, 2),
    pos,
    quat,
    pos,
    pos,
    torch.tensor([[-1.0, 1.0], [-1.0, 1.0]]),
    0.02,
    target_joint_pos=torch.zeros(2, 2),
    target_joint_vel=torch.zeros(2, 2),
    joint_position_tracking_weight=1.0,
    joint_position_tracking_std=0.15,
    joint_velocity_tracking_weight=0.5,
    joint_velocity_tracking_std=0.5,
  )
  assert reward[0] > reward[1]
  reward.sum().backward()
  assert joint_state.grad is not None
  assert joint_state.grad[1].abs().sum() > 0
