"""G1 pad contact, measurements, training objective and checkpoint selection."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from supermimic.representations import GenCoordRepresentation
from supermimic.runners.exporter import onnx_observation
from supermimic.scripts.evaluate import PadCandidates
from supermimic.tasks.punch_pad import (
  CHUQUAN_SHA256,
  PadActionCfg,
  PadMeter,
  PadObjective,
  PunchPad,
  configure_pad,
  describe_trial,
  select_pad,
)
from supermimic.tasks.ufo_robust import UfoJointPositionActionCfg, ufo_robust_env_cfg


class PadTest(unittest.TestCase):
  def test_matches_independent_mujoco_jacobian_loads(self):
    for name in ("nominal", "miss"):
      fixture = Path(__file__).with_name("fixtures") / "pad_loads.npz"
      with np.load(fixture, allow_pickle=False) as ref:
        pad = PunchPad(face_xyz=tuple(ref[name + "_xyz"]))
        data = ref[name]
      if name == "nominal":
        self.assertEqual(pad, PunchPad())
      meter = PadMeter(pad, 1, 4, "cpu")
      values = []
      for step in data:
        tip = torch.tensor(
          [[step["tip_x_m"], step["tip_y_m"], step["tip_z_m"]]], dtype=torch.float64
        )
        velocity = torch.tensor([step["vx_mps"]])
        force, _ = pad.wrench(tip, velocity, tip, contact=meter.front_contact(tip))
        values.append(-float(force[0, 0]))
      np.testing.assert_allclose(values, data["force_n"], atol=1e-6, rtol=0)
      self.assertEqual(max(values) > 0, name == "nominal")

  def test_onnx_layout_is_term_major_not_frame_major(self):
    h = torch.arange(4 * 93).reshape(1, 4, 93)
    goal = torch.full((1, 640), -1)
    x = onnx_observation({"history": h, "goal_motion": goal})
    self.assertEqual(tuple(x.shape), (1, 1012))
    self.assertEqual(x[0, :6].tolist(), [0, 1, 2, 93, 94, 95])
    self.assertEqual(x[0, 12:15].tolist(), [3, 4, 5])
    self.assertEqual(x[0, 371:373].tolist(), [371, -1])

  def test_mjlab_pad_inherits_robust_action_and_is_opt_in(self):
    cfg = ufo_robust_env_cfg()
    default = cfg.actions["joint_pos"]
    configure_pad(cfg, PunchPad())
    self.assertIsInstance(cfg.actions["joint_pos"], PadActionCfg)
    self.assertIsInstance(cfg.actions["joint_pos"], UfoJointPositionActionCfg)
    self.assertEqual(cfg.actions["joint_pos"].scale, default.scale)
    self.assertNotIsInstance(ufo_robust_env_cfg().actions["joint_pos"], PadActionCfg)

  def test_only_explicit_chuquan_jobs_get_a_pad(self):
    self.assertIsNone(select_pad(None, "any motion"))
    self.assertRaises(ValueError, select_pad, 3.0, "another clip")
    self.assertEqual(select_pad(3.0, CHUQUAN_SHA256).target_kgf, 3.0)

  def test_partial_reset_keeps_terminal_reading_and_drops_old_peak(self):
    meter = PadMeter(PunchPad(), 2, 2, "cpu")
    meter.record(0, torch.tensor([29.0, 0.0]))
    meter.record(1, torch.tensor([30.0, 35.0]))
    meter.reset(torch.tensor([0]))
    self.assertEqual(meter.samples[:, 0].tolist(), [29.0, 30.0])
    meter.record(0, torch.tensor([0.0, 1.0]))
    meter.record(1, torch.tensor([0.0, 0.0]))
    meter.reset(slice(None))
    self.assertEqual(meter.stats()["episodes"], 3)
    self.assertEqual(meter.stats()["contacts"], 2)
    self.assertEqual(meter.stats()["in_band"], 1)
    self.assertEqual(meter.stats()["at_least_target"], 2)
    self.assertEqual(meter.stats()["max_peak_n"], 35.0)
    self.assertEqual(meter.stats()["mean_peak_on_contact_n"], 32.5)

  def test_substep_trace_includes_misses_and_excludes_later_episodes(self):
    # Two control steps of four 5 ms substeps for three environments.
    loads = torch.tensor(
      [
        [0, 0, 0],
        [0, 0, 0],
        [30, 0, 40],
        [10, 0, 0],
        [0, 90, 0],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
      ],
      dtype=torch.float,
    )
    report, trace = describe_trial(
      PunchPad(),
      loads,
      0.005,
      torch.tensor([8, 4, 8]),
      torch.tensor([True, False, True]),
    )
    self.assertEqual(report["trials"], 3)
    self.assertEqual(report["contacts"], 2)
    self.assertEqual(report["in_band_and_finished"], 1)
    self.assertEqual(report["at_least_target"], 2)
    self.assertEqual(report["at_least_target_and_finished"], 2)
    self.assertEqual(report["above_band"], 1)
    self.assertEqual(report["max_peak_n"], 40.0)
    self.assertAlmostEqual(report["per_env"][0]["impulse_ns"], 0.2)
    self.assertAlmostEqual(report["per_env"][0]["contact_ms"], 10)
    self.assertAlmostEqual(report["per_env"][0]["mean_contact_n"], 20)
    self.assertIsNone(report["per_env"][1]["first_contact_s"])
    self.assertEqual(trace[4, 1], 0)

  def test_zero_negative_and_nonfinite_targets_fail(self):
    for value in (0, -1, float("nan"), float("inf")):
      self.assertRaises(ValueError, PunchPad, value)

  def test_unilateral_load_and_world_torque(self):
    pad = PunchPad(target_kgf=3.0, face_xyz=(0.532, -0.16, 1.23))
    # Tip in front of face, 10 mm compression, outside radius, withdrawing.
    tip = torch.tensor(
      [
        [0.52, -0.16, 1.23],
        [0.542, -0.16, 1.23],
        [0.55, 0.01, 1.23],
        [0.542, -0.16, 1.23],
      ]
    )
    arm = torch.tensor([[0.1, 0.0, 0.02]]).expand_as(tip)
    speed = torch.tensor([2.0, 0.5, 1.0, -2.0])
    force, torque = pad.wrench(tip, speed, arm)
    expected = torch.zeros_like(tip)
    expected[1, 0] = -16.0
    torch.testing.assert_close(force, expected, atol=0.0001, rtol=0)
    expected.zero_()
    expected[1, 1] = -0.32
    torch.testing.assert_close(torque, expected)
    self.assertAlmostEqual(pad.target_n, 29.41995)
    # Reporting threshold must never manufacture the measured load.
    other = PunchPad(target_kgf=1.0, face_xyz=pad.face_xyz)
    torch.testing.assert_close(other.wrench(tip, speed, arm)[0], force)

  def test_side_entry_behind_face_does_not_create_a_fake_spike(self):
    pad = PunchPad()
    self.assertEqual(pad.face_xyz[0], 0.500)
    meter = PadMeter(pad, 1, 4, "cpu")

    def touch(x, y=-0.16):
      return bool(meter.front_contact(torch.tensor([[x, y, 1.23]]))[0])

    self.assertFalse(touch(0.54))
    self.assertFalse(touch(0.49))
    self.assertFalse(touch(0.52, 0.1))
    self.assertFalse(touch(0.54))
    self.assertFalse(touch(0.49))
    self.assertTrue(touch(0.51))
    self.assertTrue(touch(0.52))
    meter.reset(slice(None))
    self.assertFalse(touch(0.54))


def wrist_states(pad, offsets):
  """Convert fingertip offsets from the face centre to a two-body FK batch."""
  tip = torch.tensor(offsets, dtype=torch.float64) + torch.tensor(
    pad.face_xyz, dtype=torch.float64
  )
  wrist = tip - tip.new_tensor([0.185, 0.02, 0.0])
  p = torch.stack([torch.zeros_like(wrist), wrist], dim=1)
  rot = torch.eye(3, dtype=p.dtype).repeat(len(p), 2, 1, 1)
  return p, rot, torch.zeros_like(p), torch.zeros_like(p)


class PadObjectiveTest(unittest.TestCase):
  def setUp(self):
    self.pad = PunchPad()
    self.objective = PadObjective(self.pad, wrist_index=1)

  def test_gradients_correct_misses_and_excess_compression(self):
    depth = self.pad.target_n / self.pad.stiffness_n_m
    p, rot, v, w = wrist_states(
      self.pad,
      [
        (-0.015, 0, 0),
        (depth, 0, 0),
        (depth + 0.012, 0, 0),
        (-0.015, 0.15, -0.03),
      ],
    )
    p.requires_grad_()
    cost = self.objective((p, rot, v, w), torch.full((4,), 79))
    self.assertEqual(cost.shape, (4,))
    self.assertTrue((cost >= 0).all())
    self.assertLess(cost[1], cost[0])
    self.assertLess(cost[1], cost[2])
    self.assertLess(cost[0], cost[3])
    (grad,) = torch.autograd.grad(cost.sum(), p)
    self.assertTrue(torch.isfinite(grad).all())
    self.assertTrue((grad[:, 0] == 0).all())
    self.assertLess(grad[0, 1, 0], 0)
    self.assertGreater(grad[2, 1, 0], 0)
    self.assertGreater(grad[3, 1, 1], 0)
    self.assertLess(grad[3, 1, 2], 0)

  def test_rotated_wrist_matches_same_tip_pose_and_normal_speed(self):
    p, rot, v, w = wrist_states(self.pad, [(0.015, 0, 0)] * 2)
    # A quarter turn changes the distal offset from (.15, .02) to (-.02, .15).
    rot[1, 1] = rot.new_tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    p[1, 1] += p.new_tensor([0.17, -0.13, 0])
    v[0, 1, 0] = -0.30
    w[1, 1, 2] = 2.0
    v.requires_grad_()
    w.requires_grad_()
    cost = self.objective((p, rot, v, w), torch.tensor([79, 79]))
    torch.testing.assert_close(cost[0], cost[1])
    dv, dw = torch.autograd.grad(cost.sum(), (v, w))
    self.assertLess(dv[0, 1, 0], 0)
    torch.testing.assert_close(dw[1, 1, 2], -0.15 * dv[0, 1, 0])

  def test_time_window_and_overload_guard(self):
    bodies = wrist_states(
      self.pad, [(-0.03, 0.1, 0), (0.01, 0, 0), (0.05, 0, 0), (1e4, 1e4, 0)]
    )
    cost = self.objective(bodies, torch.tensor([1, 140, 140, 79]))
    self.assertTrue((cost[:2] == 0).all())
    self.assertGreater(cost[2], 0)
    self.assertTrue(torch.isfinite(cost).all())
    self.assertTrue((cost <= 6.0).all())

  def test_optional_reward_preserves_tracking_and_backpropagates_to_action(self):
    # A single sliding joint makes the sign of d(wrist_x)/d(action) unambiguous.
    def fk(pos, quat, q, vel, omega, dq):
      axis = pos.new_tensor([1.0, 0.0, 0.0])
      return (
        torch.stack([pos, pos + q * axis], 1),
        torch.stack([quat, quat], 1),
        torch.stack([vel, vel + dq * axis], 1),
        torch.stack([omega, omega], 1),
      )

    rep = GenCoordRepresentation(1, torch.zeros(1))
    rep.dt = 0.02
    data = SimpleNamespace(soft_joint_pos_limits=torch.tensor([[[-1.0, 1.0]]]))
    cmd = SimpleNamespace(motion=SimpleNamespace(fk=fk))
    env = SimpleNamespace(
      scene={"robot": SimpleNamespace(data=data)},
      command_manager=SimpleNamespace(get_term=lambda _: cmd),
    )
    rep.bind(env, SimpleNamespace(find=lambda _: None))
    frames = torch.tensor([79, 1])
    base = wrist_states(self.pad, [(-0.015, 0, 0)] * 2)[0][:, 1].float()
    quat = torch.tensor([[1.0, 0, 0, 0]]).repeat(2, 1)
    zero = torch.zeros(2, 1)
    aux = torch.cat([base, quat], -1)
    action = torch.zeros_like(zero, requires_grad=True)
    prediction = torch.cat([torch.zeros(2, 6), action], -1)
    state = torch.zeros(2, rep.rep_state_dim)
    next_aux, next_state = rep.apply_prediction(aux, state, prediction, rep.dt)
    rest = torch.zeros_like(base)
    args = (
      next_state,
      next_aux,
      rep.joint_state(next_state),
      action,
      zero,
      *fk(base, quat, zero, rest, rest, zero),
      zero,
      zero,
      torch.zeros(2, dtype=torch.bool),
    )
    reward = rep.compute_wm_reward_from_reference
    original = reward(*args)
    torch.testing.assert_close(reward(*args, pad_frames=frames), original)
    rep.pad_objective = self.objective
    torch.testing.assert_close(reward(*args), original)
    delta = reward(*args, pad_frames=frames) - original
    bodies = rep.world_frame_bodies(next_aux, next_state)
    torch.testing.assert_close(delta, -rep.dt * self.objective(bodies, frames))
    (grad,) = torch.autograd.grad(delta.sum(), action)
    self.assertGreater(grad[0, 0], 0)
    self.assertEqual(grad[1, 0], 0)


class PadCandidatesTest(unittest.TestCase):
  def setUp(self):
    tmp = TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.job = Path(tmp.name)
    self.store = PadCandidates(self.job)
    self.actor = torch.nn.Linear(2, 1)

  def save(self, step, **changes):
    metrics = {
      "episodes": 100,
      "completed_rate": 1.0,
      "contact_rate": 1.0,
      "in_band_rate": 0.5,
      "over_rate": 0.0,
      **changes,
    }
    with torch.no_grad():
      self.actor.weight.fill_(step)
    return self.store.update(step, self.actor, metrics)

  def manifest(self):
    return json.loads(self.store.manifest_path.read_text())

  def test_ranking_rewards_completion_and_penalizes_overshoot(self):
    empty = self.save(1000, episodes=0)
    self.assertIsNone(self.store.best_path)
    self.assertIsNone(self.manifest()["history"][0]["score"])
    best = self.save(2000)
    excess = self.save(3000, in_band_rate=0.55, over_rate=0.10)
    partial = self.save(4000, in_band_rate=0.7, completed_rate=0.75)
    self.assertFalse(empty.exists())
    self.assertEqual(self.manifest()["top"], [best.name, excess.name, partial.name])
    self.assertEqual(self.store.best_path, best)
    self.assertEqual(self.manifest()["best"], best.name)
    state = torch.load(best, map_location="cpu", weights_only=True)
    self.actor.load_state_dict(state)
    self.assertTrue((self.actor.weight == 2000).all())
    digest = hashlib.sha256(best.read_bytes()).hexdigest()
    self.assertEqual(self.manifest()["history"][1]["sha256"], digest)

  def test_loss_of_balance_during_push_reduces_rank(self):
    best = self.save(50, push_completed_rate=1.0)
    self.save(200, in_band_rate=0.8, push_completed_rate=0.6)
    self.assertEqual(self.store.best_path, best)

  def test_prune_only_owned_files_and_deduplicate_latest(self):
    untouched = [self.job / "actor.pt", self.store.directory / "actor_999999.pt"]
    for path in untouched:
      path.write_bytes(b"untouched")
    paths = [self.save(i * 1000, in_band_rate=1 - i / 10) for i in range(1, 9)]
    kept = paths[:3] + paths[-2:]
    self.assertEqual([p for p in paths if p.exists()], kept)
    self.assertEqual(self.manifest()["retained"], [p.name for p in kept])
    self.assertEqual(self.manifest()["latest"], [p.name for p in paths[-2:]])
    self.assertEqual(len(self.manifest()["history"]), 8)
    new = self.save(9000, in_band_rate=1)
    self.assertEqual(self.store.best_path, new)
    self.assertEqual(len(self.manifest()["retained"]), 4)
    self.assertFalse(paths[2].exists())
    self.assertRaises(FileExistsError, PadCandidates, self.job)
    self.assertRaises(FileExistsError, self.save, 999999)
    for path in untouched:
      self.assertEqual(path.read_bytes(), b"untouched")

  def test_bad_metrics_or_duplicate_steps_leave_manifest_intact(self):
    self.save(1000)
    original = self.manifest()
    self.assertRaises(ValueError, self.save, 1000)
    self.assertRaises(ValueError, self.save, 999)
    self.assertRaises(ValueError, self.save, 2000, episodes=-1)
    for bad in (-0.01, 1.01, float("nan"), float("inf")):
      self.assertRaises(ValueError, self.save, 2000, over_rate=bad)
    self.assertEqual(self.manifest(), original)

  def test_failed_commit_preserves_previous_files_and_allows_retry(self):
    self.save(1000)
    self.save(2000, episodes=0)
    self.save(3000, episodes=0)
    original = self.manifest()
    with patch.object(Path, "replace", side_effect=OSError("disk full")):
      self.assertRaises(OSError, self.save, 4000)
    self.assertEqual(self.manifest(), original)
    self.assertEqual(
      {p.name for p in self.store.directory.iterdir()},
      {*original["retained"], "manifest.json"},
    )
    self.assertTrue(self.save(4000).exists())


if __name__ == "__main__":
  unittest.main()
