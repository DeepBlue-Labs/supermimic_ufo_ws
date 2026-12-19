"""Bounded, paired policy search on deployment experiments for the G1 12.9 clip."""

from __future__ import annotations

import numpy as np

from supermimic.pad_target import DEFAULT_PAD_KGF, N_PER_KGF, TOLERANCE, target_band_kgf

from .sim import rotation


def peak_cost(kgf, target_kgf=DEFAULT_PAD_KGF):
  """Relative error, plus a penalty for overshooting the upper limit."""
  ratio = np.asarray(kgf) / target_kgf
  error = np.abs(ratio - (1 + TOLERANCE * 4 / 15)) / 0.14
  overload = np.maximum(ratio - (1 + TOLERANCE), 0.0)
  return np.minimum(12.0, error**1.5 + 22.5 * overload**2)


def ordering(metrics):
  # Failure on any held-out rollout takes priority. The force test concerns
  # the two deployment starts without any added velocity.
  return metrics["failures"], metrics["misses"], -metrics["within"], metrics["loss"]


def perturb(rng, pairs, shape):
  v = rng.standard_normal((pairs, *shape)).astype(np.float32)
  return np.concatenate([v, -v])


def feature_basis(hidden, rank=8):
  """Low-dimensional coordinates in the existing final linear layer."""
  h = hidden.reshape(-1, hidden.shape[-1]).astype("d")
  _, vectors = np.linalg.eigh(h.T @ h)
  basis = vectors[:, -rank:][:, ::-1].T
  z = np.abs(h @ basis.T)
  scale = np.maximum(np.maximum(np.quantile(z, 0.98, axis=0), 0.6 * z.max(0)), 1.0)
  return np.ascontiguousarray(basis / scale[:, None], dtype="f")


def measure(p, scenarios, trajectory, actions, heading, target_kgf=DEFAULT_PAD_KGF):
  """Compute losses per rollout. Do not use the load on a pushed hand as a target."""
  count = actions.shape[1] // len(scenarios)
  frames = np.arange(151)[:, None]
  pushes = np.tile([s.frame if s.speed else 73 for s in scenarios], count)
  clean = np.tile([s.score_force for s in scenarios], count)
  ref_vel = np.einsum("bij,tj->tbi", heading, p.vel)
  # All recovery metrics start one control frame AFTER the impulse.
  elapsed = frames - pushes
  dv = np.linalg.norm(trajectory[:, :, 36:38] - ref_vel[:, :, :2], axis=2)
  dz = np.abs(trajectory[:, :, 2] - p.pos[:, None, 2])
  dq = np.sqrt(np.mean((trajectory[:, :, 7:36] - p.q[:, None]) ** 2, axis=2))
  gravity = rotation(trajectory[:, :, 3:7])[:, :, 2]
  tilt_err = np.arccos(np.clip((gravity * p.rot[:, None, 2]).sum(2), -1.0, 1.0))
  stable = (dv <= 0.25) & (dz <= 0.08) & (dq <= 0.15) & (tilt_err <= 0.18)
  half = (stable | (elapsed < 16) | (elapsed > 25)).all(0)
  end = stable[-10:].all(0)
  steady = (elapsed >= 16) & (elapsed <= 40)
  speed_err = np.where(steady, np.maximum(0, dv - 0.16), 0).sum(0) / 25
  lost = trajectory[:, :, 75].max(0) > 0
  high = trajectory[:, :, 73].max(0)
  low = trajectory[:, :, 72].min(0)
  failed = lost | (trajectory[:, :, 74].max(0) > 0)
  peak = trajectory[:, :, 71].max(0) / N_PER_KGF
  rmse = np.sqrt(np.mean(dq**2, 0))
  action_rate = np.sqrt(np.mean(np.diff(actions, axis=0) ** 2, axis=(0, 2)))
  # Living longer in a failed episode is not a substitute for staying upright.
  balance = (
    10 * failed
    + 4 * trajectory[:, :, 75].mean(0)
    + 2.5 * np.maximum(0, high - 0.15)
    + 5 * np.maximum(0, 0.69 - low)
    + 2.0 * speed_err
    + 1.4 * dv[-10:].mean(0)
    + 0.28 * (~half)
    + 0.6 * (~end)
  )
  tracking = 5 * rmse + 0.12 * action_rate + tilt_err.mean(0)
  # Both actual starts count more than jittered/reference states, which
  # constrain generalization without changing the pad.
  weight = np.tile([1.0 if i < 2 else 0.25 for i in range(len(scenarios))], count)
  cost = balance + tracking + np.where(clean, weight * peak_cost(peak, target_kgf), 0.0)
  loss = cost.reshape(count, -1).mean(1)
  if not np.isfinite(loss).all():
    raise RuntimeError("Nonfinite simulation cost")
  return loss, dict(
    peak=peak,
    failed=failed,
    half=half & ~failed,
    end=end & ~failed,
    high=high,
    low=low,
    rmse=rmse,
    tracking=tracking,
    balance=balance,
  )


def report(scenarios, loss, m, target_kgf=DEFAULT_PAD_KGF):
  rows = []
  for i, s in enumerate(scenarios):
    rows.append(
      dict(
        entry=["interactive", "nominal", "reference"][s.entry],
        speed=s.speed,
        angle=s.angle,
        frame=s.frame,
        dx=s.dx,
        peak_kgf=float(m["peak"][i]) if s.score_force else None,
        failed=bool(m["failed"][i]),
        stable_half=bool(m["half"][i]),
        stable_end=bool(m["end"][i]),
        tilt_deg=float(np.degrees(m["high"][i])),
        min_z=float(m["low"][i]),
        joint_rmse=float(m["rmse"][i]),
      )
    )
  peaks = m["peak"][:2]
  low, high = target_band_kgf(target_kgf)
  return dict(
    target_kgf=target_kgf,
    target_band_kgf=[low, high],
    failures=int(m["failed"].sum()),
    misses=int((peaks <= 0).sum()),
    within=int(((peaks >= low) & (peaks <= high)).sum()),
    loss=float(loss[0]),
    stable_end=int(m["end"].sum()),
    trials=rows,
  )


def propose(center, noise, loss, sigma, rng):
  """Rank mirrored trials on shared conditions, retain one incumbent."""
  pairs = len(noise) // 2
  paired = loss[: 2 * pairs]
  order = paired.argsort()
  ranks = np.empty_like(order)
  ranks[order] = np.arange(2 * pairs)
  ranks = ranks.reshape(2, pairs)
  # Rank-based gradient plus a small elite component. Clamp drift in the
  # original coordinates to keep the update local to the pretrained network.
  weights = (ranks[1] - ranks[0]).astype("f")
  step = np.einsum("i,ijk->jk", weights, noise[:pairs]) / (np.linalg.norm(weights) + 1e-8)
  direction = 0.38 * step + 0.18 * noise[order[0]]
  new = center + sigma * direction
  if loss[-1] < paired.min():
    new = center + 0.12 * sigma * step
  return np.clip(new, -0.09, 0.09).astype("f")
