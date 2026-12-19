"""Evaluate G1 recovery and rank optional virtual-pad checkpoints."""

import hashlib
import json
from collections.abc import Mapping
from copy import copy
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from supermimic.runners.exporter import ExportedPolicy
from supermimic.scripts.train_utils import isolated_rng
from supermimic.tasks.punch_pad import describe_trial


class RecoveryScore:
  """Track the first episode only. A failure takes priority over a timeout."""

  def __init__(self, n, device):
    self.live = torch.ones(n, device=device, dtype=torch.bool)
    self.hit = torch.zeros_like(self.live)
    self.finished = torch.zeros_like(self.live)
    self.streak = torch.zeros(n, device=device, dtype=torch.long)
    self.started = torch.zeros_like(self.streak)
    self.confirmed = torch.zeros_like(self.streak)
    self.stable_at_500ms = torch.zeros_like(self.live)
    self.observed_500ms = torch.zeros_like(self.live)
    self.velocity_error_500ms = torch.zeros(n, device=device)
    self.error_sum = torch.zeros(n, device=device)
    self.samples = torch.zeros_like(self.streak)

  def update(self, t, done, completed, hit, posture_ok, error, xy_speed_error):
    self.finished |= self.live & done & completed
    self.live &= ~done
    self.started.masked_fill_(self.live & hit & ~self.hit, t)
    self.hit |= self.live & hit
    past = self.live & self.hit & (t > self.started)
    stable = posture_ok & (xy_speed_error <= 0.25)
    self.streak = torch.where(past & stable, self.streak + 1, 0)
    half_second = past & (t - self.started == 25)
    self.observed_500ms |= half_second
    self.velocity_error_500ms += torch.where(half_second, xy_speed_error, 0.0)
    self.stable_at_500ms |= half_second & (self.streak >= 10)
    confirmed = (self.streak >= 10) & (self.confirmed == 0)
    self.confirmed[confirmed] = t - self.started[confirmed]
    self.error_sum += torch.where(self.live, error, 0.0)
    self.samples += self.live.long()

  def summary(self):
    reached = int(self.hit.sum())
    complete = int((self.finished & self.hit).sum())
    recovered = (self.confirmed > 0) & self.finished
    stable = int((self.stable_at_500ms & self.finished).sum())
    velocity = self.velocity_error_500ms[self.observed_500ms]
    return {
      "trials": self.live.numel(),
      "reached": reached,
      "failed_before_probe": int((~self.hit & ~self.live).sum()),
      "finished": complete,
      "stable_at_500ms_and_finished": stable,
      "stable_500ms_given_probe": stable / reached if reached else None,
      "observed_at_500ms": velocity.numel(),
      "mean_xy_velocity_error_at_500ms_mps": float(velocity.mean())
      if velocity.numel()
      else None,
      "recovered_and_finished": int(recovered.sum()),
      "completion_given_probe": complete / reached if reached else None,
      "recovery_given_probe": int(recovered.sum()) / reached if reached else None,
      "mean_confirm_s": float(self.confirmed[recovered].float().mean()) / 50
      if recovered.any()
      else None,
      "mean_live_joint_rmse_rad": float(self.error_sum.sum() / self.samples.sum())
      if self.samples.sum()
      else None,
    }


@torch.inference_mode()
def evaluate_case(runner, plan, seed, *, exported=None, pad_case=None, observer=None):
  from mjlab.utils.lab_api.math import quat_apply_inverse

  env = runner.env
  base = env.unwrapped
  push = base.event_manager.get_term_cfg("push_robot").func
  push.plan = plan
  env.seed(seed)
  obs, _ = env.reset()
  runner._seed_sim_history()
  cmd = runner.motion_cmd
  rep = runner._representation
  score = RecoveryScore(env.num_envs, env.device)
  if pad_case is not None:
    hand = base.action_manager.get_term("joint_pos")
    loads, positions = [], []
    lengths = torch.zeros_like(score.started)
  gravity = base.scene["robot"].data.gravity_vec_w
  for t in range(1, plan.frames):
    state = obs["full_state"]
    actor_input = runner._build_sim_obs_td(
      rep.represent(state),
      rep.extract_aux_state(state),
      obs["actor"],
      cmd.time_steps,
      runner._sim_context.read(base),
    )
    # Compare the post-step robot against the goal used to compute this action.
    goal_q = cmd.joint_pos.clone()
    goal_z = cmd.anchor_pos_w[:, 2].clone()
    goal_v = cmd.anchor_lin_vel_w[:, :2].clone()
    goal_g = quat_apply_inverse(cmd.anchor_quat_w, gravity)
    action = (
      runner.policy_learner.actor(actor_input)
      if exported is None
      else exported(actor_input, cmd.time_steps)
    )
    if observer is not None:
      frame = cmd.time_steps.clone()
    obs, _, dones, _ = env.step(action)
    if observer is not None:
      observer(frame, score.live, dones.bool())
    if pad_case is not None:
      loads.append(hand.meter.samples.clone())
      positions.append(hand.tip_x.clone())
      lengths += score.live.long() * base.cfg.decimation
    runner._advance_sim_history(obs["actor"], dones)
    error = (cmd.robot_joint_pos - goal_q).square().mean(-1).sqrt()
    dz = (cmd.robot_anchor_pos_w[:, 2] - goal_z).abs()
    measured_g = quat_apply_inverse(cmd.robot_anchor_quat_w, gravity)
    tilt = (goal_g * measured_g).sum(-1).clamp(-1, 1).acos()
    posture_ok = (error <= 0.15) & (dz <= 0.08) & (tilt <= 0.18)
    dv = (cmd.robot_anchor_lin_vel_w[:, :2] - goal_v).norm(dim=-1)
    tm = base.termination_manager
    completed = tm.get_term("motion_end") & ~tm.terminated
    hit = push.applied_step == base.common_step_counter
    score.update(t, dones.bool(), completed, hit, posture_ok, error, dv)
    if not score.live.any():
      break
  if score.live.any():
    raise RuntimeError("Reference did not finish at the expected frame")
  if (score.finished & ~score.hit).any():
    raise RuntimeError("Motion completed without the scheduled event")
  row = dict(probe=plan.probe, **score.summary())
  if pad_case is not None:
    report, trace = describe_trial(
      hand.pad, torch.cat(loads), base.physics_dt, lengths, score.finished
    )
    tip_x = torch.cat(positions).cpu()
    for i, trial in enumerate(report["per_env"]):
      trial["max_tip_x_m"] = float(tip_x[: trial["valid_substeps"], i].max())
    filename = f"{pad_case}.csv"
    time = np.arange(len(trace)) * base.physics_dt
    header = "time_s," + ",".join(f"env_{i}_force_n" for i in range(env.num_envs))
    np.savetxt(
      filename,
      np.column_stack([time, trace.numpy()]),
      delimiter=",",
      fmt="%.7f",
      header=header,
      comments="",
    )
    row.update(case=pad_case, pad_enabled=hand.enabled, force_csv=filename, pad=report)
  return row


def summarize_cases(cases):
  """Weight by actual probes, excluding zero-delta controls from push totals."""
  result = {}
  for name, disturbed in (("control", False), ("disturbed", True)):
    rows = [row for row in cases if any(row["probe"][1:]) == disturbed]
    counts = {
      key: sum(row[key] for row in rows)
      for key in ("trials", "reached", "finished", "stable_at_500ms_and_finished")
    }
    reached = counts["reached"]
    result[name] = {
      **counts,
      "failed_before_probe": counts["trials"] - reached,
      "stable_500ms_given_probe": counts["stable_at_500ms_and_finished"] / reached
      if reached
      else None,
    }
  return result


def evaluate(runner, plan, args):
  actor = runner.policy_learner.actor
  exported = None
  if args.checkpoint.suffix.lower() == ".onnx":
    exported = ExportedPolicy(args.checkpoint)
  else:
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    try:
      actor.load_state_dict(state)
    except RuntimeError as exc:
      raise ValueError(
        "策略维度与当前网络不符，训练和评测的 --compact 须一致。smoke 权重仅供自检。"
      ) from exc
    actor.eval()
  runner._representation._proprio_noise_bounds.zero_()
  source = {
    "checkpoint": str(args.checkpoint),
    "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
  }
  if args.pad is not None:
    hand = runner.action_manager.get_term("joint_pos")
    cases = []
    for name, vx, vy in (
      ("free", 0, 0),
      ("pad", 0, 0),
      ("pad_pos_x", 1, 0),
      ("pad_neg_x", -1, 0),
      ("pad_pos_y", 0, 1),
      ("pad_neg_y", 0, -1),
    ):
      hand.enabled = name != "free"
      probe = (plan.peak, vx * args.speed, vy * args.speed)
      row = evaluate_case(
        runner, replace(plan, probe=probe), args.seed, exported=exported, pad_case=name
      )
      cases.append(row)
      print(
        name,
        json.dumps(
          {k: v for k, v in row["pad"].items() if k != "per_env"}, allow_nan=False
        ),
      )
    return {
      **source,
      "pad_config": asdict(args.pad),
      "target_n": args.pad.target_n,
      "cases": cases,
    }
  phases = sorted(
    {min(10, plan.last), plan.peak, min(round(plan.frames * 0.6), plan.last)}
  )
  cases = []
  for t in phases:
    for vx, vy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
      probe = (t, vx * args.speed, vy * args.speed)
      row = evaluate_case(
        runner, replace(plan, probe=probe), args.seed, exported=exported
      )
      print(json.dumps(row, allow_nan=False), flush=True)
      cases.append(row)
  totals = summarize_cases(cases)
  print(json.dumps(totals, allow_nan=False), flush=True)
  return {
    "summary": totals,
    "cases": cases,
    **source,
  }


_RATES = ("completed_rate", "contact_rate", "in_band_rate", "over_rate")


def _rank(row):
  return (
    row["score"],
    -row["over_rate"],
    row["completed_rate"],
    row["contact_rate"],
    row["episodes"],
    row["step"],
  )


class PadCandidates:
  """One writer per new run. The caller chooses the sampling interval."""

  def __init__(self, directory: str | Path, *, target_info=None):
    self.target_info = target_info or {}
    self.directory = Path(directory).resolve() / "pad_candidates"
    self.directory.mkdir(parents=True, exist_ok=False)
    self.manifest_path = self.directory / "manifest.json"
    self.best_path: Path | None = None
    self._history: list[dict] = []
    self._retained: set[str] = set()

  def update(
    self, step: int, actor: torch.nn.Module, metrics: Mapping[str, float | int]
  ) -> Path:
    """Save a snapshot. Windows without valid episodes are recent-only."""
    last_step = self._history[-1]["step"] if self._history else 0
    if type(step) is not int or step <= last_step:
      raise ValueError("Candidate steps must be positive and strictly increasing")
    episodes = metrics["episodes"]
    if type(episodes) is not int or episodes < 0:
      raise ValueError("Expected a nonnegative integer episode count")
    rates = {name: float(metrics[name]) for name in _RATES}
    rates["push_completed_rate"] = float(metrics.get("push_completed_rate", 1.0))
    if not all(0 <= value <= 1 for value in rates.values()):
      raise ValueError("Expected finite rates in [0, 1]")

    # Discount target hits when completion drops. Charge excess load in full.
    score = (
      min(rates["completed_rate"], rates["push_completed_rate"])
      * (1 + rates["in_band_rate"]) - rates["over_rate"]
    )
    path = self.directory / f"actor_{step:06d}.pt"
    row = {
      "step": step,
      "file": path.name,
      "episodes": episodes,
      **rates,
      "score": score if episodes else None,
    }
    if "eligible" in metrics:
      row.update(eligible=bool(metrics["eligible"]), path_ok=bool(metrics["path_ok"]))
    history = [*self._history, row]
    eligible = (r for r in history if r["episodes"] and r.get("eligible", True))
    top = [r["file"] for r in sorted(eligible, key=_rank, reverse=True)[:3]]
    latest = [r["file"] for r in history[-2:]]
    retained = set(top + latest)
    manifest = {
      **self.target_info,
      "score_formula": "min(completed_rate, push_completed_rate) * (1 + in_band_rate) - over_rate",
      "best": top[0] if top else None,
      "top": top,
      "latest": latest,
      "retained": sorted(retained),
      "history": history,
    }

    # Publish the new actor first, then atomically commit its index before pruning.
    # Exclusive creation also protects files added by other tools in this directory.
    with TemporaryDirectory(dir=self.directory) as staging:
      snapshot = Path(staging) / path.name
      index = Path(staging) / self.manifest_path.name
      torch.save(actor.state_dict(), snapshot)
      with snapshot.open("rb") as saved:
        row["sha256"] = hashlib.file_digest(saved, "sha256").hexdigest()
      index.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
      path.hardlink_to(snapshot)
      try:
        index.replace(self.manifest_path)
      except Exception:
        path.unlink(missing_ok=True)
        raise

    self._history = history
    self.best_path = self.directory / top[0] if top else None
    obsolete = self._retained - retained
    self._retained = retained
    for name in obsolete:
      (self.directory / name).unlink(missing_ok=True)
    return path


def train_with_pad_checks(runner, args, plan, job, build_runner):
  auto = getattr(args, "auto_pad", False)
  pool = PadCandidates(job, target_info=args.pad.target_info() if auto else None)
  probe = replace(plan, probe=(plan.peak, 0.0, 0.0))
  check = copy(args)
  check.mode, check.num_envs, check.seed = "evaluate", 128, 20261216
  if auto:
    check.num_envs = min(check.num_envs, args.num_envs)
  with isolated_rng(args.device):
    validation = build_runner(check, probe, job)
  frozen = validation.policy_learner.actor
  frozen.eval()
  validation._representation._proprio_noise_bounds.zero_()
  actor = runner.policy_learner.actor

  def validate(step):
    if step % 1000 and step not in (50, 200, 500, args.iterations):
      return
    with isolated_rng(args.device):
      frozen.load_state_dict(actor.state_dict())
      if auto:
        from supermimic.scripts.pad_stage import validate_auto
        report = validate_auto(validation, plan, check)
        with (job / "pad_validation.jsonl").open("a") as log:
          log.write(json.dumps({"step": step, "seed": check.seed, **report}, allow_nan=False) + "\n")
        if step:
          pool.update(step, actor, report["metrics"])
        return
      row = evaluate_case(validation, probe, check.seed, pad_case="latest_pad")
      # Keep the pad active. Check recovery separately so a push can never
      # contribute to the measured force used for ranking.
      recovery = evaluate_case(
        validation, replace(plan, probe=(plan.peak, -0.5, 0.0)), check.seed
      )
    pad = row["pad"]
    trials = pad.pop("per_env")
    n = len(trials)
    metrics = {
      "episodes": n,
      "completed_rate": pad["finished"] / n,
      "contact_rate": sum(t["finished"] and t["peak_n"] > 0 for t in trials) / n,
      "in_band_rate": pad["in_band_and_finished"] / n,
      "over_rate": pad["above_band"] / n,
      "push_completed_rate": recovery["finished"] / n,
    }
    report = {
      "step": step, "seed": check.seed, "probe": probe.probe, **pad,
      "joint_rmse_rad": row["mean_live_joint_rmse_rad"],
      "stable_500ms_and_finished": row["stable_at_500ms_and_finished"],
      "recovery_neg_x": recovery,
    }
    print("[pad validation]", json.dumps(report, allow_nan=False), flush=True)
    with (job / "pad_validation.jsonl").open("a") as log:
      log.write(json.dumps(report, allow_nan=False) + "\n")
    if step:
      pool.update(step, actor, metrics)

  try:
    validate(0)
    runner.iteration_callback = validate
    runner.run()
  finally:
    runner.iteration_callback = None
    validation.env.close()
  return {"candidate_manifest": str(pool.manifest_path), "best_actor": str(pool.best_path) if pool.best_path else None}
