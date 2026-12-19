"""Calibration, trajectory checks and per-strike validation for --auto-pad."""

import hashlib
import json
from copy import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply

from supermimic.pad_target import N_PER_KGF, positive_kgf, target_band_kgf
from supermimic.runners.exporter import ExportedPolicy
from supermimic.scripts.evaluate import evaluate_case
from supermimic.scripts.train_utils import isolated_rng
from supermimic.tasks import ROBUST_TASK_ID
from supermimic.tasks.auto_pad import arm_indices
from supermimic.tasks.pad_plan import (
  DAMPING, FPS, HANDS, OFFSETS, RADIUS, STIFFNESS, TIME_TOLERANCE, calibrate, detect_strikes, restore_pad,
)


def digest(path):
  with path.open("rb") as stream:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def find_parent(file, name):
  return next((p / name for p in file.parents if (p / name).is_file()), None)


def teacher_path(args):
  if args.teacher_onnx:
    source = args.teacher_onnx.with_name("source_reference.npz")
    if not source.is_file() or digest(source) != args.motion_sha:
      raise ValueError("ONNX 预览要求同目录有与 --motion 一致的 source_reference.npz。")
    return args.teacher_onnx
  actor = args.init_dir / "actor.pt"
  manifest = find_parent(actor, "run.json")
  if not manifest:
    raise ValueError("第一阶段权重缺少上级 run.json，请保留训练目录结构。")
  run = json.loads(manifest.read_text())
  if (run.get("mode") != "train" or run.get("task") != ROBUST_TASK_ID
      or run.get("pad") or run.get("pad_objective") or run.get("auto_pad")
      or run.get("motion_sha256") != args.motion_sha):
    raise ValueError("请使用同一个 NPZ 训练的第一阶段无靶 UFO 权重。")
  if run.get("network") != ("compact" if args.compact else "full"):
    raise ValueError("两阶段网络规格需一致，请核对 --compact。")
  return actor


class Trace:
  """First episode only. Save post-action kinematics against the command just used."""

  def __init__(self, runner, frames, with_force=False):
    self.base = runner.env.unwrapped
    self.cmd = runner.motion_cmd
    self.wrists, self.elbows, self.shoulders = arm_indices(self.cmd.cfg.body_names)
    n, device = runner.env.num_envs, runner.env.device
    self.offset = torch.tensor(OFFSETS, device=device).expand(n, -1, -1)
    self.arms = torch.full((frames, n, 4, 2, 3), torch.nan, device=device)
    self.loads = torch.zeros((frames, n, self.base.cfg.decimation), device=device)
    self.finished = torch.zeros(n, dtype=torch.bool, device=device)
    self.hand = self.base.action_manager.get_term("joint_pos") if with_force else None
    self.t = 1
    self.aligned = torch.ones(n, dtype=torch.bool, device=device)

  def __call__(self, frame, live, done):
    self.aligned &= ~live | (frame == self.t)
    pos = self.cmd.robot_body_pos_w - self.base.scene.env_origins[:, None]
    wrist = pos[:, self.wrists]
    fist = wrist + quat_apply(self.cmd.robot_body_quat_w[:, self.wrists], self.offset)
    arms = torch.stack((fist, wrist, pos[:, self.elbows], pos[:, self.shoulders]), dim=1)
    self.arms[self.t] = torch.where((live & ~done)[:, None, None, None], arms, torch.nan)
    if self.hand is not None:
      self.loads[self.t] = torch.where(live[:, None], self.hand.meter.samples.T, 0)
    tm = self.base.termination_manager
    self.finished |= live & done & tm.get_term("motion_end") & ~tm.terminated
    self.t += 1

  def arrays(self):
    if not self.aligned.all():
      raise ValueError("动作相位与回放不一致，不能比较同帧拳路。")
    if not torch.isfinite(self.loads).all() or (self.loads < 0).any():
      raise ValueError("测力记录含无效数值。")
    # Frame 0 is the reset, the terminal observation is already the next reset.
    # Only use [1, T-2] for statistics. Pad those two slots for tensor indexing.
    arms = self.arms.cpu().numpy()
    arms[0], arms[-1] = arms[1], arms[-2]
    ok = self.finished.cpu().numpy()
    if not np.isfinite(arms[:, ok]).all():
      raise ValueError("完成动作的环境存在缺失姿态。")
    return arms, self.loads.cpu().numpy(), ok


def deviations(pad, paths, ref, contact=None):
  """Per trial, take the worst strike so a good first punch cannot hide a bad one."""
  results = []
  for s, (lo, hi) in zip(pad.strikes, pad.windows(), strict=True):
    hand = HANDS.index(s.hand)
    t = int(np.ceil(s.contact_frame))
    start, end = max(1, t - 10), min(pad.frames - 1, s.reach_frame + 11)
    d = paths[:, :, 0, hand] - ref[:, None, 0, hand]
    if contact is not None:
      # Exempt the normal component only on frames with measured pressure.
      window = slice(lo, hi + 1)
      normal = np.array(s.normal)
      disp = (d[window] @ normal) * contact[window]
      d[window] -= disp[..., None] * normal
    distances = np.linalg.norm(d, axis=-1)
    reach = slice(max(1, s.reach_frame - 6), min(pad.frames - 1, s.reach_frame + 7))
    peak = (paths[reach, :, 0, hand] @ s.normal).argmax(0) + reach.start
    results.append(np.stack([
      distances[start:t].mean(0), distances[t:end].mean(0), distances[start:end].max(0),
      np.abs(peak - s.reach_frame) if contact is None else np.zeros_like(peak),
    ], axis=1))
  return np.maximum.reduce(results)


def path_limits(pad, paths, ref):
  # Bound tolerance to avoid accepting an arbitrarily noisy teacher. Units m, frames.
  natural = np.quantile(deviations(pad, paths, ref), 0.90, axis=0)
  return np.clip(natural + [0.008, 0.008, 0.01, 1],
                 [0.020, 0.020, 0.035, 2], [0.055, 0.055, 0.08, 4]).tolist()


def record_teacher(args, plan, job, build_runner, nominal):
  source = teacher_path(args)
  probe = replace(plan, probe=(plan.peak, 0.0, 0.0))
  check = copy(args)
  check.mode, check.pad, check.pad_objective = "evaluate", None, False
  check.num_envs, check.seed = min(16, args.num_envs), 20261216
  with isolated_rng(args.device):
    runner = build_runner(check, probe, job)
    try:
      exported = None
      if args.teacher_onnx:
        exported = ExportedPolicy(source)
      else:
        actor = runner.policy_learner.actor
        actor.load_state_dict(torch.load(source, weights_only=True, map_location="cpu"))
        actor.eval()
      runner._representation._proprio_noise_bounds.zero_()
      trace = Trace(runner, plan.frames)
      row = evaluate_case(runner, probe, check.seed, exported=exported, observer=trace)
      paths, _, ok = trace.arrays()
    finally:
      runner.env.close()
  if ok.mean() < 0.8:
    raise ValueError(f"第一阶段空挥仅完成 {int(ok.sum())}/{len(ok)}，要求至少 80%，停止放靶。")
  complete = paths[:, ok]
  median = np.median(complete[:, :, 0], axis=1)
  nearest = np.square(complete[:, :, 0] - median[:, None]).mean((0, 2, 3)).argmin()
  ref = complete[:, nearest].copy()
  try:
    pad = calibrate(nominal, ref[:, 0])
  except ValueError as exc:
    raise ValueError(f"第一阶段空挥完成 {int(ok.sum())}/{len(ok)}。{exc}") from exc
  info = {
    "motion_sha256": args.motion_sha, "teacher": str(source), "teacher_sha256": digest(source),
    "teacher_trials": row["trials"], "teacher_finished": row["finished"],
    "representative_env": int(np.flatnonzero(ok)[nearest]), "seed": check.seed,
    "limits_pre_m_return_m_max_m_reach_frames": path_limits(pad, complete, ref),
  }
  return ref, pad, info


def calibrated_target(info, requested):
  """The saved plane, load and scoring band belong to the same experiment."""
  try:
    band = info["target_band_kgf"]
    # Early reference files stored only the interval and the force in newtons.
    kgf = positive_kgf(info.get("target_kgf", band[0]))
    valid = (
      len(band) == 2
      and np.allclose(band, target_band_kgf(kgf), rtol=1e-12, atol=0)
      and np.isclose(info["target_n"], kgf * N_PER_KGF, rtol=1e-12, atol=0)
    )
  except (KeyError, TypeError, ValueError, IndexError, OverflowError):
    valid = False
  if not valid:
    raise ValueError("标定文件中的拳靶目标与力度区间不一致。")
  if requested is not None and requested != kgf:
    raise ValueError(f"评测目标与标定的 {kgf:g} kgf 不一致。请沿用保存的目标，或重新标定并训练。")
  return kgf


def prepare_stage(args, plan, job, build_runner):
  if args.mode == "evaluate":
    stored = find_parent(args.checkpoint, "pad_reference.npz")
    if stored and args.pad_reference and digest(stored) != digest(args.pad_reference):
      raise ValueError("评测必须沿用该训练的标定文件，不能更换靶位。")
    source = stored or args.pad_reference
    if not source:
      raise ValueError("自动靶评测需要同一训练目录的 pad_reference.npz 或 --pad-reference。")
    with np.load(source, allow_pickle=False) as saved:
      info = json.loads(saved["info"].item())
      ref = saved["arms"]
    if info["motion_sha256"] != args.motion_sha or ref.shape != (plan.frames, 4, 2, 3):
      raise ValueError("保存的第一阶段轨迹与动作文件不匹配。")
    if not np.isfinite(ref).all() or info["arms_sha256"] != hashlib.sha256(ref.tobytes()).hexdigest():
      raise ValueError("第一阶段轨迹校验失败。")
    args.pad_kgf = calibrated_target(info, args.pad_kgf)
    pad = restore_pad(plan.frames, info["calibrated"], args.pad_kgf)
    info.update(pad.target_info())
    if (info["windows"] != [list(w) for w in pad.windows()]
        or info["stiffness_n_m"] != STIFFNESS or info["damping_ns_m"] != DAMPING
        or info["radius_m"] != RADIUS):
      raise ValueError("靶位与保存的标定不一致，请核对版本。")
  else:
    nominal = detect_strikes(args.motion, args.pad_kgf)
    ref, pad, info = record_teacher(args, plan, job, build_runner, nominal)
    info.update(
      arms_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),
      nominal=[s.report() for s in nominal.strikes], calibrated=[s.report() for s in pad.strikes],
      windows=list(pad.windows()), stiffness_n_m=STIFFNESS, damping_ns_m=DAMPING, radius_m=RADIUS,
      physics_dt=0.002, **pad.target_info(),
    )
  args.reference, args.pad = ref, pad
  args.limits = info["limits_pre_m_return_m_max_m_reach_frames"]
  if len(args.limits) != 4 or not all(0 < x < float("inf") for x in args.limits):
    raise ValueError("拳路筛选阈值无效。")
  np.savez_compressed(job / "pad_reference.npz", arms=ref, info=json.dumps(info, allow_nan=False))
  print("[auto-pad]", json.dumps(info, ensure_ascii=False, allow_nan=False), flush=True)
  return info


def score_loads(pad, loads, finished, *, disturbed=False):
  """Never pool the peaks of different strikes. The denominator includes misses."""
  # Compare using the simulator's precision, including both endpoints.
  dtype = loads.dtype if np.issubdtype(loads.dtype, np.floating) else np.float64
  low, high = np.asarray(pad.peak_band_n, dtype=dtype)
  rows = []
  for strike, (lo, hi) in zip(pad.strikes, pad.windows(), strict=True):
    wave = loads[lo:hi + 1].transpose(1, 0, 2).reshape(len(finished), -1)
    peak = wave.max(1).astype(np.float64)
    hit = peak > 0
    first = lo - 1 + (wave > 0).argmax(1) / loads.shape[-1]
    on_time = hit & (np.abs(first - strike.contact_frame) <= TIME_TOLERANCE)
    over = peak > high
    good = (peak >= low) & ~over & on_time & finished
    rows.append({
      "hand": strike.hand, "expected_frame": strike.contact_frame,
      "first_frames": [float(t) if h else None for t, h in zip(first, hit, strict=True)],
      "peak_kgf": (peak / N_PER_KGF).tolist(),
      "contact_ms": ((wave > 0).sum(1) * 1000 / FPS / loads.shape[-1]).tolist(),
      "trials": len(finished), "contacts": int(hit.sum()), "misses": int((~hit).sum()),
      "off_time": int((hit & ~on_time).sum()), "below_target": int((hit & (peak < low)).sum()),
      "above_band": int(over.sum()), "qualified": None if disturbed else int(good.sum()),
    })
  return rows


def check_case(runner, plan, args, name, vx, vy, *, exported=None, save_trace=False):
  hand = runner.action_manager.get_term("joint_pos")
  hand.enabled = name != "free"
  trace = Trace(runner, plan.frames, with_force=True)
  frame = int(np.clip(round(args.pad.strikes[0].contact_frame), plan.first, plan.last))
  case = evaluate_case(runner, replace(plan, probe=(frame, vx, vy)), args.seed,
                       exported=exported, observer=trace)
  paths, loads, ok = trace.arrays()
  if save_trace:
    output = f"{name}.npz"
    np.savez_compressed(output, arms=paths, loads_n=loads, finished=ok, physics_dt=0.002)
    case["trace"] = output
  case["case"] = name
  case["finished_mask"] = ok.tolist()
  if vx == vy == 0:
    contact = (loads[:, ok] > 0).any(-1) if hand.enabled else None
    errors = deviations(args.pad, paths[:, ok], args.reference, contact)
    q90 = np.quantile(errors, 0.9, axis=0) if len(errors) else None
    case["path_p90_m_m_m_frames"] = q90.tolist() if q90 is not None else None
    case["path_ok"] = bool(q90 is not None and np.all(q90 <= args.limits))
  if hand.enabled:
    case["strikes"] = score_loads(args.pad, loads, ok, disturbed=bool(vx or vy))
  return case


def candidate_metrics(cases):
  free, pad, *recovery = cases
  strikes = pad["strikes"]
  n = pad["trials"]
  attempts = n * len(strikes)
  completion = min(free["finished"], pad["finished"]) / n
  recovery_rate = min(c["finished"] / c["trials"] for c in recovery)
  path_ok = free["path_ok"] and pad["path_ok"]
  return {
    "episodes": n, "completed_rate": completion, "push_completed_rate": recovery_rate,
    "contact_rate": sum(s["contacts"] for s in strikes) / attempts,
    "in_band_rate": sum(s["qualified"] for s in strikes) / attempts,
    "over_rate": sum(s["above_band"] for s in strikes) / attempts,
    "path_ok": path_ok,
    "eligible": bool(path_ok and completion >= 0.90 and recovery_rate >= 0.80
                     and all(s["qualified"] >= 0.5 * n for s in strikes)),
  }


def validate_auto(runner, plan, args, *, exported=None, full=False):
  speed = args.speed if full else 0.5
  tests = [("free", 0, 0), ("pad", 0, 0), ("pad_neg_x", -speed, 0)]
  if full:
    tests.extend([("pad_pos_x", speed, 0), ("pad_pos_y", 0, speed), ("pad_neg_y", 0, -speed)])
  cases = [
    check_case(runner, plan, args, *test, exported=exported, save_trace=full)
    for test in tests
  ]
  metrics = candidate_metrics(cases)
  print("[auto-pad validation]", json.dumps(metrics, allow_nan=False), flush=True)
  return {**args.pad.target_info(), "metrics": metrics, "cases": cases}


def evaluate_auto(runner, plan, args):
  runner._representation._proprio_noise_bounds.zero_()
  exported = None
  if args.checkpoint.suffix.lower() == ".onnx":
    exported = ExportedPolicy(args.checkpoint)
  else:
    actor = runner.policy_learner.actor
    actor.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu"))
    actor.eval()
  return {
    "checkpoint": str(args.checkpoint), "checkpoint_sha256": digest(args.checkpoint),
    **validate_auto(runner, plan, args, exported=exported, full=True),
  }
