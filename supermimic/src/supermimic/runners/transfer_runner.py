"""Run a deployment-domain search and select checkpoints on fixed scenarios."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from supermimic.transfer.population import Population, load_actor
from supermimic.transfer.search import (
  feature_basis,
  measure,
  ordering,
  perturb,
  propose,
  report,
)
from supermimic.transfer.sim import (
  Profile,
  Worlds,
  compile_batch,
  conditions,
  sha,
  validation_cases,
)


def write_json(path, obj):
  stage = path.with_suffix(".json.tmp")
  stage.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
  stage.replace(path)


def brief(metrics):
  rows = metrics["trials"]
  return dict(
    target_kgf=metrics["target_kgf"],
    kgf=[round(x["peak_kgf"], 4) for x in rows[:3]],
    failures=metrics["failures"],
    in_range=metrics["within"],
    loss=round(metrics["loss"], 5),
    rear=[
      (x["entry"], x["angle"], round(x["tilt_deg"], 1), x["failed"])
      for x in rows
      if x["speed"] == 1 and x["angle"] in (135, 225)
    ],
  )


def summary(metrics, concise):
  if not concise:
    return json.dumps(brief(metrics))
  peaks = [row["peak_kgf"] for row in metrics["trials"][:2]]
  return (
    f"目标 {metrics['target_kgf']:g} kgf    失稳 {metrics['failures']}/{len(metrics['trials'])}    "
    f"手动 {peaks[0]:.5f} / 自动 {peaks[1]:.5f} kgf    "
    f"达标 {metrics['within']}/2"
  )


def evaluate(worlds, pop, tests, target_kgf):
  traj, actions, heading = worlds.roll(pop, tests)
  loss, metrics = measure(worlds.p, tests, traj, actions, heading, target_kgf)
  return report(tests, loss, metrics, target_kgf)


def check_policies(args, profile):
  tests = validation_cases()
  actors = (
    [args.actor]
    if args.actor
    else [
      args.profile / "actor_009000.pt",
      args.profile / "actor_00064.pt",
    ]
  )
  with tempfile.TemporaryDirectory(prefix="g1-transfer-") as root:
    library = Path(root) / "batch.so"
    compile_batch(args.runtime, library)
    worlds = Worlds(profile, args.runtime, library, len(tests), args.workers)
    try:
      for path in actors:
        policy = Population(load_actor(path, args.device), args.device)
        results = evaluate(worlds, policy, tests, args.pad_kgf)
        print(path.name, summary(results, True), flush=True)
    finally:
      worlds.close()


@torch.inference_mode()
def train(args):
  torch.set_num_threads(1)
  torch.manual_seed(args.seed)
  torch.backends.cuda.matmul.allow_tf32 = False
  rng = np.random.default_rng(args.seed)
  profile = Profile(args.profile)
  if args.check:
    return check_policies(args, profile)
  actor_hash = sha(args.actor)
  if actor_hash != profile.meta["actor_sha256"]:
    raise ValueError(
      "微调需要与起步数据匹配的初始策略。复测其他策略请使用 transfer-check --actor。"
    )
  size = 2 * args.pairs + 1
  n_cases = len(conditions(np.random.default_rng(0), 0))
  if size * n_cases > 1024:
    raise ValueError("并行回放超过 1024 个，请减小 --pairs。")
  args.output.mkdir(exist_ok=True, parents=True)
  # The first and last validation always save separate full actor snapshots.
  if (
    shutil.disk_usage(args.output).free
    < min(args.generations, 2) * args.actor.stat().st_size
  ):
    raise SystemExit(f"{args.output} 空间不足，请用 --output 指向可用空间充足的目录。")
  job = Path(tempfile.mkdtemp(prefix="transfer-", dir=args.output.resolve()))
  (job / "actors").mkdir()
  print("RUN", job, flush=True)
  if args.concise:
    print(
      f"初始策略 {args.actor.name}    设备 {args.device}    "
      f"搜索 {args.generations} 轮    每轮 {args.pairs} 对候选",
      flush=True,
    )
  params = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
  params.update(
    actor_sha256=actor_hash,
    target_kgf=args.pad_kgf,
    profile=profile.meta,
    physics_dt=0.002,
    control_dt=0.02,
    torch=torch.__version__,
    mujoco="3.3.6",
  )
  write_json(job / "run.json", params)
  library = job / "batch.so"
  compile_batch(args.runtime, library)
  actor = load_actor(args.actor, args.device)
  pop = Population(actor, args.device)
  tests = validation_cases()
  worlds = Worlds(
    profile, args.runtime, library, max(size * n_cases, len(tests)), args.workers
  )
  try:
    base = evaluate(worlds, pop, tests, args.pad_kgf)
    print("BASELINE", summary(base, args.concise), flush=True)
    write_json(job / "baseline.json", base)
    base_peaks = [row["peak_kgf"] for row in base["trials"][:2]]
    basis = feature_basis(torch.stack(pop.features).cpu().numpy(), args.rank)
    pop.features.clear()
    pop.basis = torch.from_numpy(basis).to(args.device)
    center = np.zeros((29, args.rank), dtype="f")
    best = base
    best_gen = 0
    best_x = center.copy()
    best_file = None
    records = []
    total = time.monotonic()
    for gen in range(1, args.generations + 1):
      begin = time.monotonic()
      # Keep the original assumption of small changes in joint targets.
      progress = gen / args.generations
      sigma = args.sigma * (1.0 - 0.82 * progress)
      cases = conditions(rng, progress)
      noise = perturb(rng, args.pairs, center.shape)
      xs = np.concatenate([center + sigma * noise, center[None, :, :]])
      pop.set_weights(xs)
      states, actions, heading = worlds.roll(pop, cases, count=size)
      loss, details = measure(profile, cases, states, actions, heading, args.pad_kgf)
      if gen == 1:
        # Last member has exactly zero change to every parameter.
        peaks = details["peak"].reshape(size, -1)[-1, :2]
        np.testing.assert_allclose(peaks, base_peaks, atol=0.03)
      elite = xs[loss.argmin()].copy()
      center = propose(center, noise, loss, sigma, rng)
      line = dict(
        generation=gen,
        sigma=sigma,
        loss=float(loss[-1]),
        winner=float(loss.min()),
        environments=size * n_cases,
        failed=int(details["failed"].sum()),
        max_rear_speed=cases[4].speed,
        wall_s=round(time.monotonic() - begin, 2),
      )
      with (job / "train.jsonl").open("a") as f:
        f.write(json.dumps(line, allow_nan=False) + "\n")
      if args.concise:
        print(
          f"TRAIN  {gen}/{args.generations}    回放 {line['environments']} 条    "
          f"中心损失 {line['loss']:.4f}    最低损失 {line['winner']:.4f}",
          flush=True,
        )
      else:
        print("TRAIN", json.dumps(line), flush=True)
      if gen not in (1, args.generations) and gen % args.check_every:
        continue
      # Model selection uses fixed unperturbed starts plus 22 recovery cases.
      ranked = []
      for label, x in [("center", center), ("elite", elite)]:
        pop.set_weights(x[None])
        metrics = evaluate(worlds, pop, tests, args.pad_kgf)
        ranked.append((ordering(metrics), label, metrics, x.copy()))
      _, label, check, current = min(ranked, key=lambda item: item[0])
      pop.set_weights(current[None])
      name = f"actor_{gen:05d}.pt"
      path = job / "actors" / name
      tmp = path.with_suffix(".tmp")
      torch.save(pop.checkpoint(), tmp)
      tmp.replace(path)
      if ordering(check) < ordering(best):
        best, best_gen, best_x, best_file = check, gen, current.copy(), name
      rec = dict(generation=gen, which=label, metrics=check, actor=name, sha256=sha(path))
      records.append(rec)
      with (job / "validation.jsonl").open("a") as f:
        f.write(json.dumps(rec, allow_nan=False) + "\n")
      keep = {x["actor"] for x in records[-2:]}
      keep.update(
        x["actor"] for x in sorted(records, key=lambda x: ordering(x["metrics"]))[:3]
      )
      index = dict(
        target_kgf=args.pad_kgf,
        generation=gen,
        best_generation=best_gen,
        best_file=best_file,
        latest=name,
        best=best,
        retained={x["actor"]: x["sha256"] for x in records if x["actor"] in keep},
      )
      write_json(job / "selection.json", index)
      for old in records:
        if old["actor"] not in keep:
          (job / "actors" / old["actor"]).unlink(missing_ok=True)
      print("CHECK", gen, summary(check, args.concise), "BEST", best_gen, flush=True)
      # A failed exploratory batch cannot discard the previous champion.
      if gen % max(4, args.check_every * 2) == 0 and best_gen:
        center = (0.55 * center + 0.45 * best_x).astype("f")
      with (job / "optimizer.tmp").open("wb") as f:
        np.savez(
          f,
          center=center,
          basis=basis,
          best=best_x,
          generation=gen,
          rng_json=json.dumps(rng.bit_generator.state),
        )
      (job / "optimizer.tmp").replace(job / "optimizer.npz")
    index.update(
      seconds=round(time.monotonic() - total, 2),
      generations=args.generations,
      training_rollouts=args.generations * size * n_cases,
      actor=str(job / "actors" / best_file if best_file else args.actor.resolve()),
    )
    write_json(job / "result.json", index)
    if args.concise:
      print(
        f"DONE   完成 {args.generations} 轮    训练回放 {index['training_rollouts']} 条    "
        f"最佳轮次 {best_gen}",
        flush=True,
      )
      print("选中策略", index["actor"], flush=True)
    else:
      print("DONE", index["actor"], json.dumps(brief(best)), flush=True)
  finally:
    worlds.close()
