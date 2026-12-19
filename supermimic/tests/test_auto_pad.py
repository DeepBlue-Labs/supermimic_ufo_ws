"""Second-stage gates, without GPU or external policies."""

import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.scripts.evaluate import PadCandidates
from supermimic.scripts.pad_stage import (
  candidate_metrics, deviations, score_loads, teacher_path,
)
from supermimic.scripts.train import PUNCH, parse_punch_args
from supermimic.tasks.auto_pad import AutoPadObjective, Schedule, contact_step
from supermimic.tasks.pad_plan import (
  HANDS, OFFSETS, AutoPad, Strike, _checked, _kinematics, calibrate, detect_strikes,
)
from supermimic.tasks.punch_pad import N_PER_KGF

RIGHT = Strike("right", 7, 10.0, 13, (0.5, 0, 1), (1.0, 0, 0))
LEFT = Strike("left", 18, 20.0, 23, (0, 0.5, 1), (0, 1.0, 0))
PAIR = AutoPad(40, (RIGHT, LEFT))


def test_detection_matches_real_g1_and_uses_actual_free_flight():
  nominal = detect_strikes(PUNCH)
  strike, = nominal.strikes
  assert strike.hand == "right" and strike.contact_frame == pytest.approx(76.33, abs=0.02)
  assert strike.centre_m == pytest.approx((0.5325, -0.2447, 1.2165), abs=0.001)
  model, pos, rot = _kinematics(PUNCH)
  fists = []
  for hand, offset in zip(HANDS, OFFSETS, strict=True):
    w = model.body(hand + "_wrist_yaw_link").id
    fists.append(pos[:, w] + rot[:, w] @ offset)
  actual = np.stack(fists, axis=1)
  shift = np.array([0.015, -0.04, 0.02])
  calibrated = calibrate(nominal, np.roll(actual, 2, axis=0) + shift)
  updated = calibrated.strikes[0]
  assert updated.contact_frame == pytest.approx(strike.contact_frame + 2)
  assert updated.centre_m == pytest.approx(strike.centre_m + shift)
  with pytest.raises(ValueError, match="靶心偏移 20.00 cm"):
    calibrate(nominal, actual + np.array([0.0, 0.2, 0.0]))
  with pytest.raises(ValueError, match="正向穿越"):
    calibrate(nominal, np.zeros_like(actual))


def test_mirrored_npz_without_body_cache_and_standing(tmp_path):
  with np.load(PUNCH) as src:
    data = {k: src[k] for k in src if not k.startswith("body_")}
  names = data["joint_names"].tolist()
  ix = [names.index(name.replace("left_", "right_") if name.startswith("left_")
                    else name.replace("right_", "left_")) for name in names]
  signs = np.array([-1 if "roll" in n or "yaw" in n else 1 for n in names])
  for k in ("joint_pos", "joint_vel"):
    data[k] = data[k][:, ix] * signs
  data["root_pos_w"][:, 1] *= -1
  data["root_quat_w"][:, [1, 3]] *= -1
  path = tmp_path / "unnamed.npz"
  np.savez(path, **data)
  strike, = detect_strikes(path).strikes
  assert strike.hand == "left" and abs(strike.contact_frame - 76.33) < 1
  for key in ("root_pos_w", "root_quat_w", "joint_pos"):
    data[key][:] = data[key][0]
  np.savez(path, **data)
  with pytest.raises(ValueError, match="未检出"):
    detect_strikes(path)
  np.savez(path, **{**data, "joint_names": data["joint_names"][::-1]})
  with pytest.raises(ValueError, match="关节"):
    detect_strikes(path)


def test_two_strikes_and_independent_replica_frames():
  timeline = Schedule(PAIR, "cpu")
  event, hand, normal, _, _ = timeline.lookup(torch.tensor([10, 20, 0, 38, 15, 16]))
  assert event.tolist() == [0, 1, -1, -1, 0, 1]
  assert hand[:2].tolist() == [1, 0]
  assert normal[:2].tolist() == [[1, 0, 0], [0, 1, 0]]
  with pytest.raises(ValueError, match="重叠"):
    _checked(40, [RIGHT, replace(LEFT, contact_frame=11)])


def test_normal_forces_no_back_or_rim_entry_and_no_stale_arm():
  n = torch.tensor([[0.0, 1, 0]]).expand(5, -1)
  tip = torch.tensor([[0.0, 0.02941995, 0], [0, 0.03, 0], [0.13, 0.03, 0],
                      [0, -0.01, 0], [0, 0.03, 0]])
  load, armed, _, _ = contact_step(
    tip, torch.zeros_like(tip), n, torch.zeros_like(n),
    torch.tensor([True, True, True, True, False]),
    torch.tensor([True, False, True, False, True]),
  )
  assert load.tolist() == pytest.approx([29.41995, 0, 0, 0, 0])
  assert armed.tolist() == [True, False, False, True, False]


def test_meter_counts_per_strike_misses_overload_out_of_time_and_push():
  loads = np.zeros((40, 6, 10))
  loads[11, :, 0] = np.array([3.05, 2.99, 3.31, 0, 3.2, 3.1]) * N_PER_KGF
  loads[6, 4, 0] = 5
  loads[21, 1, 0] = 3.1 * N_PER_KGF
  done = np.array([True] * 5 + [False])
  a, b = score_loads(PAIR, loads, done)
  assert a["qualified"] == b["qualified"] == 1
  assert a["misses"] == a["above_band"] == a["below_target"] == a["off_time"] == 1
  assert b["misses"] == 5 and a["contact_ms"][0] == 2
  assert all(s["qualified"] is None for s in score_loads(PAIR, loads, done, disturbed=True))


def test_path_gate_detects_drift_and_respects_only_contact_normal():
  ref = np.zeros((40, 4, 2, 3))
  paths = ref[:, None].copy()
  paths[11, 0, 0, 1, 0] += 0.08
  contact = np.zeros((40, 1), dtype=bool)
  contact[11] = True
  assert deviations(PAIR, paths, ref, contact)[0, 2] == 0
  assert deviations(PAIR, paths, ref)[0, 2] == pytest.approx(0.08)
  paths[11, 0, 0, 1, 1] += 0.09
  assert deviations(PAIR, paths, ref, contact)[0, 2] == pytest.approx(0.09)
  paths[8, 0, 0, 1, 0] += 0.1
  assert deviations(PAIR, paths, ref, contact)[0, 2] == pytest.approx(0.1)


@pytest.mark.parametrize(("target", "direction"), [(3.0, -1), (1.5, 1)])
def test_peak_gradient_once_per_hit_and_only_on_autonomous_contact(target, direction):
  names = [hand + "_" + link + "_link" for link in ("wrist_yaw", "elbow", "shoulder_roll")
           for hand in HANDS]
  ref = np.zeros((40, 4, 2, 3), dtype=np.float32)
  ref[:, 0] = OFFSETS
  ref[:, 1, 1] = (0.335, -0.02, 1)
  ref[:, 0, 1] += ref[:, 1, 1]
  goal = AutoPadObjective(replace(PAIR, target_kgf=target), ref, names, "cpu")
  pos = torch.zeros((4, 6, 3))
  pos[:, 1] = torch.tensor(ref[0, 1, 1])
  pos.requires_grad_()
  rot = torch.eye(3).expand(4, 6, -1, -1)
  bodies = pos, rot, torch.zeros_like(pos), torch.zeros_like(pos)
  # Normal, free, pushed and new event entered from behind.
  goal.begin_rollout(torch.tensor([[1., 0, 0, 1, 0, 0], [0, 0, 0, 1, 0, 0],
                                   [1, 1, 0, 1, 0, 0], [1, 0, -1, 1, 0, 0]]))
  cost = goal(bodies, torch.full((4,), 10))
  if target == 3.0:
    assert cost[0] < 0
  torch.testing.assert_close(cost[1:], torch.zeros(3), atol=1e-6, rtol=0)
  cost.sum().backward()
  # The same 20 N hit needs more pressure for 3 kgf, less for 1.5 kgf.
  assert pos.grad[0, 1, 0] * direction > 0 and torch.isfinite(pos.grad).all()
  next_cost = goal(bodies, torch.full((4,), 11))
  assert next_cost[0].abs() < 1e-6


def test_reject_distorted_or_partial_success_even_if_peak_is_good(tmp_path):
  pool = PadCandidates(tmp_path)
  actor = torch.nn.Linear(2, 1)
  strike = {"contacts": 4, "qualified": 4, "above_band": 0}
  free = {"finished": 4, "path_ok": False}
  pad = {"finished": 4, "trials": 4, "path_ok": True, "strikes": [strike, dict(strike)]}
  cases = [free, pad, {"finished": 4, "trials": 4}]
  pool.update(1, actor, candidate_metrics(cases))
  assert pool.best_path is None
  free["path_ok"] = True
  pad["strikes"][1]["qualified"] = 0
  pool.update(2, actor, candidate_metrics(cases))
  assert pool.best_path is None
  pad["strikes"][1]["qualified"] = 4
  saved = pool.update(3, actor, candidate_metrics(cases))
  assert pool.best_path == saved


def test_cannot_train_automatic_pad_from_scratch_or_use_old_pad_as_teacher(tmp_path, monkeypatch):
  monkeypatch.setattr(sys, "argv", ["train", "train", "--auto-pad"])
  with pytest.raises(SystemExit):
    parse_punch_args()
  monkeypatch.setattr(sys, "argv", ["train", "train"])
  args = parse_punch_args()
  assert not args.auto_pad and args.pad is None and not args.pad_objective
  (tmp_path / "run.json").write_text(json.dumps({"mode": "train", "pad": {"target_kgf": 3}}))
  with pytest.raises(ValueError, match="第一阶段"):
    teacher_path(SimpleNamespace(teacher_onnx=None, init_dir=tmp_path, motion_sha="a"))


def test_saved_plan_reused_and_rejects_invalid_geometry():
  from supermimic.tasks.pad_plan import restore_pad
  saved = json.loads(json.dumps([s.report() for s in PAIR.strikes]))
  assert restore_pad(PAIR.frames, saved) == PAIR
  saved[0]["normal"] = [0, 0, 0]
  with pytest.raises(ValueError, match="参数"):
    restore_pad(PAIR.frames, saved)


def test_stage_two_requires_matching_run_and_three_files(tmp_path, monkeypatch):
  from supermimic.tasks import ROBUST_TASK_ID
  from supermimic.tasks.punch_pad import CHUQUAN_SHA256
  monkeypatch.setattr(sys, "argv", ["train", "train", "--auto-pad", "--init-dir", str(tmp_path)])
  for name in ("actor.pt", "critic.pt"):
    (tmp_path / name).touch()
  with pytest.raises(SystemExit):
    parse_punch_args()
  (tmp_path / "world_model.pt").touch()
  args = parse_punch_args()
  assert args.pad_objective and args.auto_pad and args.pad is None
  manifest = {"task": ROBUST_TASK_ID, "mode": "train", "network": "full",
              "motion_sha256": CHUQUAN_SHA256}
  (tmp_path / "run.json").write_text(json.dumps(manifest))
  assert teacher_path(args) == tmp_path / "actor.pt"
  for extra in ({"motion_sha256": "wrong"}, {"pad_objective": True}, {"network": "compact"}):
    (tmp_path / "run.json").write_text(json.dumps({**manifest, **extra}))
    with pytest.raises(ValueError):
      teacher_path(args)


def test_custom_target_moves_nominal_plane_and_survives_calibration(monkeypatch):
  monkeypatch.setattr(sys, "argv", ["train", "preview", "--auto-pad", "--pad-kgf", "2.5"])
  args = parse_punch_args()
  pad = detect_strikes(PUNCH, target_kgf=args.pad_kgf)
  assert pad.target_n == pytest.approx(24.516625)
  default = detect_strikes(PUNCH)
  assert pad.strikes[0].centre_m[0] - default.strikes[0].centre_m[0] == pytest.approx(0.004903325)
  assert pad.strikes[0].contact_frame > default.strikes[0].contact_frame
  model, pos, rot = _kinematics(PUNCH)
  ids = [model.body(hand + "_wrist_yaw_link").id for hand in HANDS]
  fists = np.stack([pos[:, i] + rot[:, i] @ offset for i, offset in zip(ids, OFFSETS, strict=True)], 1)
  calibrated = calibrate(pad, fists)
  assert calibrated.target_kgf == 2.5
  assert calibrated.strikes == pad.strikes


@pytest.mark.parametrize("value", ["-1", "0", "nan", "inf", "1e309"])
def test_invalid_force_is_rejected_by_every_pad_mode(monkeypatch, value):
  for extra in ([], ["--auto-pad"], ["--pad-objective"]):
    monkeypatch.setattr(sys, "argv", ["train", "preview", *extra, "--pad-kgf", value])
    with pytest.raises(SystemExit):
      parse_punch_args()


def test_scoring_uses_saved_goal_for_every_fist_including_endpoints():
  pad = replace(PAIR, target_kgf=4.0)
  loads = np.zeros((40, 6, 10), dtype=np.float32)
  loads[[11, 21], :, 0] = np.array([4.0, 4.4, 3.1, 4.41, 0, 4.1]) * N_PER_KGF
  done = np.array([True] * 5 + [False])
  for s in score_loads(pad, loads, done):
    assert (s["qualified"], s["below_target"], s["above_band"], s["misses"]) == (2, 1, 1, 1)
    assert s["peak_kgf"][2] == pytest.approx(3.1)


def test_evaluation_reads_the_calibrated_goal_and_rejects_mismatch(tmp_path):
  import hashlib

  from supermimic.scripts.pad_stage import prepare_stage
  from supermimic.tasks.pad_plan import DAMPING, RADIUS, STIFFNESS

  pad = replace(PAIR, target_kgf=2.5)
  ref = np.zeros((40, 4, 2, 3))
  info = dict(
    motion_sha256="motion", arms_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),
    calibrated=[s.report() for s in pad.strikes], windows=list(pad.windows()),
    stiffness_n_m=STIFFNESS, damping_ns_m=DAMPING, radius_m=RADIUS,
    target_kgf=2.5, target_band_kgf=[2.5, 2.75], target_n=24.516625,
    limits_pre_m_return_m_max_m_reach_frames=[0.03, 0.04, 0.04, 2],
  )
  source = tmp_path / "pad_reference.npz"
  output = tmp_path / "eval"
  output.mkdir()
  args = SimpleNamespace(mode="evaluate", checkpoint=tmp_path / "policy.pt", pad_reference=None,
                         motion_sha="motion", pad_kgf=None)
  np.savez(source, arms=ref, info=json.dumps(info))
  prepare_stage(args, pad, output, None)
  assert args.pad == pad and args.pad_kgf == 2.5
  args.pad_kgf = 3
  with pytest.raises(ValueError, match="目标"):
    prepare_stage(args, pad, output, None)
  args.pad_kgf = None
  info["target_band_kgf"] = [3, 3.3]
  np.savez(source, arms=ref, info=json.dumps(info))
  with pytest.raises(ValueError, match="目标"):
    prepare_stage(args, pad, output, None)


def test_unreachable_force_does_not_silently_drop_the_strike():
  with pytest.raises(ValueError, match="目标力度"):
    detect_strikes(PUNCH, target_kgf=1000.0)


def test_target_is_persisted_in_candidate_manifest(tmp_path):
  target = replace(PAIR, target_kgf=4.0)
  pool = PadCandidates(tmp_path, target_info=target.target_info())
  # A great force score alone should not promote an unstable policy.
  stats = dict(episodes=4, completed_rate=1, push_completed_rate=0.5,
               contact_rate=1, in_band_rate=1, over_rate=0, path_ok=True, eligible=False)
  pool.update(1, torch.nn.Linear(1, 1), stats)
  manifest = json.loads(pool.manifest_path.read_text())
  assert manifest["target_kgf"] == 4.0 and manifest["target_band_kgf"] == [4.0, 4.4]
  assert manifest["best"] is None


def test_stage_two_cli_and_fixed_pad_accept_the_same_custom_target(tmp_path, monkeypatch):
  for name in ("actor.pt", "critic.pt", "world_model.pt"):
    (tmp_path / name).touch()
  base = ["train", "train", "--pad-kgf", "4.25", "--init-dir", str(tmp_path)]
  monkeypatch.setattr(sys, "argv", [*base, "--auto-pad"])
  args = parse_punch_args()
  assert args.pad_kgf == 4.25 and args.pad_objective
  monkeypatch.setattr(sys, "argv", [*base, "--pad-objective"])
  assert parse_punch_args().pad.target_kgf == 4.25


def test_reference_with_band_and_newtons_can_still_be_read():
  from supermimic.scripts.pad_stage import calibrated_target

  assert calibrated_target({"target_n": 29.41995, "target_band_kgf": [3.0, 3.3]}, None) == 3


def test_auto_pad_meter_and_scoring_agree_when_slightly_below_target():
  from supermimic.tasks.punch_pad import PadMeter

  pad = replace(PAIR, target_kgf=4.0)
  meter = PadMeter(pad, 3, 1, "cpu")
  meter.record(0, torch.tensor([3.95, 4.2, 4.5]) * N_PER_KGF)
  meter.reset(slice(None))
  assert meter.stats()["in_band"] == 1
