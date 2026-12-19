"""Check the bundled motion, G1 models and push recovery workflow."""

import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from mjlab.managers import EventManager, EventTermCfg
from tensordict import TensorDict

from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.scripts import train
from supermimic.scripts.evaluate import RecoveryScore, summarize_cases
from supermimic.scripts.train import PUNCH, ROOT, TrainConfig
from supermimic.tasks import ROBUST_TASK_ID
from supermimic.tasks.punch_pad import CHUQUAN_SHA256
from supermimic.tasks.ufo_robust import (
  MotionPush,
  PushPlan,
  configure_motion,
  motion_plan,
  ufo_robust_env_cfg,
)


def test_preview_uses_packaged_motion_from_another_directory(tmp_path, monkeypatch, capsys):
  monkeypatch.chdir(tmp_path)
  monkeypatch.setattr(sys, "argv", ["train.py", "preview", "--device", "cpu"])
  train.main()
  out = capsys.readouterr().out
  assert str(PUNCH) in out
  assert ROBUST_TASK_ID in out
  assert not (tmp_path / "runs").exists()


def test_task_id_still_selects_generic_training(monkeypatch):
  called = []
  monkeypatch.setattr(sys, "argv", ["train.py", "SuperMimic-GenCoord-G1"])
  monkeypatch.setattr(train, "train_task", lambda: called.append(sys.argv[1]))
  train.main()
  assert called == ["SuperMimic-GenCoord-G1"]


def test_bundled_motion_and_training_task():
  assert sha256(PUNCH.read_bytes()).hexdigest() == CHUQUAN_SHA256
  plan = motion_plan(PUNCH, 20000)
  assert (plan.frames, plan.peak) == (151, 74)
  cfg = TrainConfig.from_task(ROBUST_TASK_ID)
  configure_motion(cfg.env, PUNCH, plan)
  assert Path(cfg.env.commands["motion"].motion_file).samefile(PUNCH)
  assert cfg.runner.history_length == 4
  assert cfg.runner.actor_obs == "proprio"
  assert {
    "ufo_default_pos", "ufo_link_mass", "ufo_friction",
    "ufo_penalty_curriculum", "ufo_initial_state_noise_curriculum",
  } <= set(cfg.env.events)
  assert cfg.env.events["push_robot"].params["plan"] == plan


@pytest.mark.parametrize("relative", [
  "mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml",
  "supermimic/src/ufo/data/robots/g1/g1_29dof.xml",
])
def test_model_has_meshes_and_matches_motion(relative, tmp_path, monkeypatch):
  monkeypatch.chdir(tmp_path)
  model = mujoco.MjModel.from_xml_path(str(ROOT / relative))
  assert model.nmesh == 35
  with np.load(PUNCH, allow_pickle=False) as f:
    assert (model.nq, model.nv, model.njnt) == (36, 35, 30)
    assert [model.joint(i).name for i in range(1, 30)] == f["joint_names"].tolist()


class Body:
  def __init__(self):
    self.indexing = SimpleNamespace(
      free_joint_v_adr=torch.arange(1, 7), free_joint_q_adr=torch.arange(7)
    )


def scene(plan, n=4, step=0):
  env = SimpleNamespace(
    num_envs=n,
    device="cpu",
    step_dt=0.02,
    episode_length_buf=torch.zeros(n, dtype=torch.long),
    reset_buf=torch.zeros(n, dtype=torch.bool),
    common_step_counter=step,
    scene={"robot": Body()},
    sim=SimpleNamespace(
      data=SimpleNamespace(
        qvel=torch.ones(n, 8),
        qpos=torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
      )
    ),
  )
  cfg = EventTermCfg(func=MotionPush, mode="step", params={"plan": plan})
  mgr = EventManager({"push_robot": cfg}, env)
  mgr.reset(torch.arange(n))
  return env, mgr


class TestRecovery(unittest.TestCase):
  def test_angular_delta_uses_live_body_frame(self):
    env, mgr = scene(PushPlan(100, 33, probe=(8, 0.3, 0.0)))
    env.episode_length_buf.fill_(8)
    env.sim.data.qpos[:, 3:] = torch.tensor([0.5**0.5, 0, 0, 0.5**0.5])
    mgr.get_term_cfg("push_robot").func.delta[:, 3] = 0.4
    mgr.apply(mode="step", dt=0.02)
    expected = torch.ones(4, 8)
    expected[:, 1] = 1.3
    expected[:, 5] = 0.6
    torch.testing.assert_close(env.sim.data.qvel, expected)

  def test_speed_error_at_half_second_counts_against_stability(self):
    score = RecoveryScore(2, "cpu")
    for t in range(1, 37):
      done = torch.full((2,), t == 36)
      dv = torch.tensor([0.45 if t == 33 else 0.1, 0.05])
      score.update(
        t,
        done,
        done,
        torch.full((2,), t == 8),
        torch.ones(2, dtype=torch.bool),
        torch.zeros(2),
        dv,
      )
    result = score.summary()
    self.assertEqual(result["stable_at_500ms_and_finished"], 1)
    self.assertAlmostEqual(result["stable_500ms_given_probe"], 0.5)
    self.assertAlmostEqual(result["mean_xy_velocity_error_at_500ms_mps"], 0.25)

  def test_scheduled_push_is_additive_and_skips_terminal_lanes(self):
    env, mgr = scene(PushPlan(100, 33, probe=(33, 0.3, 0.0)))
    marker = env.external_velocity_step
    env.episode_length_buf[:] = torch.tensor([32, 33, 33, 34])
    env.reset_buf[2] = True
    env.common_step_counter = 78
    mgr.apply(mode="step", dt=0.02)
    expected = torch.ones(4, 8)
    expected[1, 1] = 1.3
    torch.testing.assert_close(env.sim.data.qvel, expected)
    self.assertIs(env.external_velocity_step, marker)
    self.assertEqual(marker.tolist(), [-1, 78, -1, -1])
    mgr.reset(torch.tensor([2]))
    env.episode_length_buf += 1
    env.reset_buf.zero_()
    env.common_step_counter += 1
    mgr.apply(mode="step", dt=0.02)
    self.assertEqual(marker.tolist(), [79, 78, -1, -1])
    event = mgr.get_term_cfg("push_robot").func
    self.assertEqual(event.stats(), {"pushes": 2, "before_1s": 2, "near_peak": 2})

  def test_zero_probe_leaves_current_velocity_unchanged(self):
    env, mgr = scene(PushPlan(100, 33, probe=(8, 0.0, 0.0)))
    env.episode_length_buf.fill_(8)
    mgr.apply(mode="step", dt=0.02)
    self.assertTrue((env.sim.data.qvel == 1).all())
    self.assertTrue((env.external_velocity_step == -1).all())
    self.assertTrue((mgr.get_term_cfg("push_robot").func.applied_step == 0).all())
    self.assertEqual(mgr.get_term_cfg("push_robot").func.stats()["pushes"], 0)

  def test_curriculum_covers_early_peak_and_late_with_recovery_time(self):
    torch.manual_seed(123)
    plan = PushPlan(100, 33)
    env, mgr = scene(plan, n=4096, step=20000)
    push = mgr.get_term_cfg("push_robot").func
    scheduled = push.when > 0
    self.assertTrue(0.72 < scheduled.float().mean() < 0.78)
    self.assertEqual(push.when[scheduled].min().item(), 8)
    self.assertEqual(push.when.max().item(), 73)
    self.assertGreater(((push.when - 33).abs() <= 5).sum().item(), 1050)
    self.assertTrue((push.delta[~scheduled] == 0).all())
    self.assertTrue((push.delta[:, 2] == 0).all())
    speed = push.delta[:, :2].norm(dim=1)
    self.assertTrue(0.47 < speed.max() <= 0.50001)
    self.assertTrue(0.45 < push.delta[:, 3:].abs().max() <= 0.5)
    env.common_step_counter = 1000
    mgr.reset(torch.arange(4096))
    self.assertLessEqual(push.delta[:, :2].norm(dim=1).max(), 0.121)
    env.common_step_counter = 0
    mgr.reset(torch.arange(4096))
    self.assertFalse((push.when > 0).any())
    self.assertRaises(ValueError, PushPlan, 34, 10)
    self.assertRaises(ValueError, PushPlan, 100, 33, probe=(74, 0.3, 0.0))

  def test_only_policy_sampling_prefers_post_push_and_stops_at_resets(self):
    torch.manual_seed(5)
    schema = {
      name: FieldSpec(dtype=torch.bool)
      for name in ("terminated", "truncated", "wm_discontinuity")
    }
    schema["t"] = FieldSpec(dtype=torch.long)
    buf = ReplayBuffer(schema, 64, 1)
    buf.enable_recovery_sampling(fraction=0.25, steps=12)
    for t in range(80):  # wrap around, then reset 4 frames after the push
      buf.insert(
        TensorDict(
          {
            "t": torch.tensor([t]),
            "wm_discontinuity": torch.tensor([t == 62]),
            "terminated": torch.tensor([t == 66]),
            "truncated": torch.tensor([False]),
          },
          batch_size=[1],
        )
      )
    dyn = buf.sample(8, 8192)["t"]
    self.assertFalse(((dyn[:, 0] <= 62) & (dyn[:, -1] >= 63)).any())
    policy, padded = buf.sample_causal(4, 8192)
    t = policy["t"][:, -1]
    self.assertGreater(((t >= 63) & (t <= 66)).float().mean(), 0.17)
    self.assertLess(((t >= 67) & (t <= 74)).float().mean(), 0.13)
    self.assertTrue((policy["t"][t == 63] == torch.tensor([60, 61, 62, 63])).all())
    self.assertTrue(padded[t == 67, :-1].all())
    self.assertTrue((t >= 16).all())

  def test_preview_chooses_fastest_feasible_frame_for_each_clip(self):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / "clip.npz"
      pos = np.zeros((100, 29))
      vel = np.zeros_like(pos)
      vel[20] = 1
      vel[80] = 2  # too close to motion end
      arrays = dict(
        joint_pos=pos,
        joint_vel=vel,
        joint_names=np.arange(29).astype(str),
        root_pos_w=pos[:, :3],
        root_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (100, 1)),
        root_lin_vel_w=pos[:, :3],
        root_ang_vel_w=pos[:, :3],
      )
      np.savez(path, fps=50, **arrays)
      self.assertEqual(motion_plan(path, 20000), PushPlan(100, 20))
      np.savez(path, fps=30, **arrays)
      self.assertRaises(ValueError, motion_plan, path, 20000)

  def test_training_event_replaces_the_background_timer_only_in_new_job(self):
    cfg = ufo_robust_env_cfg()
    configure_motion(cfg, "demo.npz", PushPlan(100, 33))
    self.assertEqual(cfg.commands["motion"].sampling_mode, "start")
    self.assertEqual(cfg.events["push_robot"].mode, "step")
    self.assertIs(cfg.events["push_robot"].func, MotionPush)
    self.assertEqual(ufo_robust_env_cfg().events["push_robot"].mode, "interval")

  def test_metrics_exclude_pre_push_failure_and_ignore_auto_reset_episodes(self):
    score = RecoveryScore(4, "cpu")
    for t in range(1, 26):
      done = torch.tensor([t == 2, t == 6, t == 24, t == 24])
      end = torch.tensor([False, False, t == 24, t == 24])
      hit = torch.tensor([False, t == 5, t == 5, t == 5])
      stable = torch.tensor([True, True, True, False])
      score.update(t, done, end, hit, stable, torch.full((4,), 0.05), torch.zeros(4))
    result = score.summary()
    self.assertEqual(result["reached"], 3)
    self.assertEqual(result["finished"], 2)
    self.assertEqual(result["recovered_and_finished"], 1)
    self.assertIsNone(result["mean_xy_velocity_error_at_500ms_mps"])
    self.assertAlmostEqual(result["mean_confirm_s"], 0.2, places=5)

  def test_summary_uses_reached_counts_and_separates_sham(self):
    def case(vx, reached, stable):
      return dict(
        probe=(10, vx, 0.0),
        trials=8,
        reached=reached,
        finished=reached,
        stable_at_500ms_and_finished=stable,
      )

    totals = summarize_cases([case(0.0, 8, 8), case(0.5, 8, 6), case(-0.5, 2, 0)])
    self.assertEqual(totals["disturbed"]["trials"], 16)
    self.assertEqual(totals["disturbed"]["stable_500ms_given_probe"], 0.6)
    self.assertEqual(totals["control"]["stable_500ms_given_probe"], 1.0)
    self.assertIsNone(
      summarize_cases([case(0.5, 0, 0)])["disturbed"]["stable_500ms_given_probe"]
    )

  def test_early_stability_does_not_hide_a_late_loss_of_balance(self):
    score = RecoveryScore(2, "cpu")
    for t in range(1, 37):
      done = torch.full((2,), t == 36)
      stable = torch.tensor([t < 25, True])
      score.update(
        t, done, done, torch.full((2,), t == 8), stable, torch.zeros(2), torch.zeros(2)
      )
    result = score.summary()
    self.assertEqual(result["finished"], 2)
    self.assertEqual(result["stable_at_500ms_and_finished"], 1)
