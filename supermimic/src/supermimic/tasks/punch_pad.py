"""Compliant virtual pad for the right-hand tip of the G1 chuquan clip."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from mjlab.entity.data import compute_velocity_from_cvel
from mjlab.utils.lab_api.math import quat_apply

from supermimic.pad_target import DEFAULT_PAD_KGF, N_PER_KGF, TOLERANCE
from supermimic.tasks.ufo_robust import (
  UfoJointPositionAction,
  UfoJointPositionActionCfg,
)

# Distal collision sphere in the G1 right wrist's local coordinates.
TIP_OFFSET_M = (0.15, 0.02, 0.0)
TIP_RADIUS_M = 0.035
CHUQUAN_SHA256 = "6238accb726d7d52641ca7f3636dace3005f781ee084ee53dcccefc309516f46"


@dataclass(frozen=True)
class PunchPad:
  """Coordinates are relative to each environment, independent of the moving base."""

  target_kgf: float = DEFAULT_PAD_KGF
  face_xyz: tuple[float, float, float] = (0.500, -0.24, 1.23)
  radius_m: float = 0.12
  stiffness_n_m: float = 1000.0
  damping_ns_m: float = 12.0
  tolerance: float = TOLERANCE

  def __post_init__(self):
    if not 0 < self.target_n < math.inf:
      raise ValueError("Expected a positive finite target in kgf")
    if not (
      0 < self.radius_m < math.inf
      and 0 < self.stiffness_n_m < math.inf
      and 0 <= self.damping_ns_m < math.inf
      and 0 <= self.tolerance < 1
      and len(self.face_xyz) == 3
      and all(map(math.isfinite, self.face_xyz))
    ):
      raise ValueError("Invalid virtual pad geometry or compliance")

  @property
  def target_n(self):
    return self.target_kgf * N_PER_KGF

  @property
  def peak_band_n(self):
    return self.target_n * (1 - self.tolerance), self.target_n * (1 + self.tolerance)

  def inside(self, tip):
    _, y, z = self.face_xyz
    radial_sq = (tip[:, 1] - y).square() + (tip[:, 2] - z).square()
    return radial_sq <= self.radius_m**2

  def normal_load(self, depth, speed_x):
    """Shared spring and damping response, before contact gating."""
    return (self.stiffness_n_m * depth + self.damping_ns_m * speed_x).relu()

  def wrench(self, tip, speed_x, arm, *, contact=None):
    """World wrench ON the wrist. The pad receives its opposite normal force."""
    depth = tip[:, 0] - self.face_xyz[0]
    touching = (depth > 0) & self.inside(tip) if contact is None else contact
    load = self.normal_load(depth, speed_x)
    force = torch.zeros_like(tip)
    force[:, 0] = -torch.where(touching, load, 0.0)
    return force, torch.cross(arm, force, dim=-1)


def select_pad(target_kgf, motion_sha256):
  if target_kgf is None:
    return None
  if motion_sha256 != CHUQUAN_SHA256:
    raise ValueError(
      "This fixed pad placement is calibrated for motions/chuquan_1209.npz"
    )
  return PunchPad(target_kgf=target_kgf)


def describe_trial(pad, loads, dt, valid_substeps, finished):
  """Score one episode per environment, including a terminating control step."""
  if not (0 < dt < math.inf and loads.ndim == 2 and loads.numel()):
    raise ValueError("Invalid trace dimensions or sample time")
  samples, batch = loads.shape
  if valid_substeps.shape != (batch,) or finished.shape != (batch,):
    raise ValueError("Mismatched episode metadata")
  if ((valid_substeps < 1) | (valid_substeps > samples)).any():
    raise ValueError("Invalid first episode duration")
  valid = torch.arange(samples, device=loads.device)[:, None] < valid_substeps
  trace = (
    torch.where(valid, loads, 0.0).cpu() + 0.0
  )  # Normalize negative zeros for CSV.
  if not torch.isfinite(trace).all() or (trace < 0).any():
    raise ValueError("Invalid normal force")
  low, high = pad.peak_band_n
  rows = []
  for wave, done, duration in zip(
    trace.T, finished.tolist(), valid_substeps.tolist(), strict=True
  ):
    indices = (wave > 0).nonzero().flatten()
    count = indices.numel()
    peak = float(wave.max())
    total = float(wave.double().sum())
    rows.append(
      {
        "finished": done,
        "valid_substeps": duration,
        "peak_n": peak,
        "peak_kgf": peak / N_PER_KGF,
        "at_least_target": peak >= pad.target_n,
        "mean_contact_n": total / count if count else None,
        "impulse_ns": total * dt,
        "contact_ms": count * dt * 1000,
        "first_contact_s": int(indices[0]) * dt if count else None,
        "peak_time_s": int(wave.argmax()) * dt if count else None,
        "in_band": low <= peak <= high,
      }
    )
  contacts = [row["peak_n"] for row in rows if row["peak_n"] > 0]
  return {
    "trials": batch,
    "finished": sum(row["finished"] for row in rows),
    "contacts": len(contacts),
    "misses": batch - len(contacts),
    "peak_band_n": [low, high],
    "at_least_target": sum(row["at_least_target"] for row in rows),
    "at_least_target_and_finished": sum(
      row["at_least_target"] and row["finished"] for row in rows
    ),
    "in_band_and_finished": sum(row["in_band"] and row["finished"] for row in rows),
    "above_band": sum(peak > high for peak in contacts),
    "mean_peak_on_contact_n": sum(contacts) / len(contacts) if contacts else None,
    "max_peak_n": max(contacts, default=0.0),
    "per_env": rows,
  }, trace


class PadMeter:
  """Per-substep loads and peak statistics for episodes that ended in training."""

  def __init__(self, pad, n, decimation, device):
    self.pad = pad
    self.samples = torch.zeros((decimation, n), device=device)
    self.peak = torch.zeros(n, device=device)
    self.active = torch.zeros(n, device=device, dtype=torch.bool)
    self.armed = torch.zeros_like(self.active)
    self.episodes = torch.zeros(n, device=device, dtype=torch.long)
    self.contacts = torch.zeros_like(self.episodes)
    self.at_least_target = torch.zeros_like(self.episodes)
    self.in_band = torch.zeros_like(self.episodes)
    self.total_peak = torch.zeros_like(self.peak)
    self.highest = torch.zeros_like(self.peak)

  def front_contact(self, tip):
    # An approach from the side or a reset behind the plane must not store
    # spring energy. Re-arm only on the free side of the target.
    ahead = tip[:, 0] <= self.pad.face_xyz[0]
    contact = self.armed & ~ahead & self.pad.inside(tip)
    self.armed.copy_(ahead | contact)
    return contact

  def record(self, substep, load):
    self.samples[substep].copy_(load)
    self.active.fill_(True)
    self.peak.copy_(torch.maximum(self.peak, load))

  def reset(self, ids):
    # The environment auto-resets before returning terminal data to the caller.
    # Leave the latest substep samples intact until the next control step.
    peak = self.peak[ids]
    self.episodes[ids] += self.active[ids]
    self.contacts[ids] += peak > 0
    self.at_least_target[ids] += peak >= self.pad.target_n
    low, high = self.pad.peak_band_n
    self.in_band[ids] += (peak >= low) & (peak <= high)
    self.total_peak[ids] += peak
    self.highest[ids] = torch.maximum(self.highest[ids], peak)
    self.active[ids] = False
    self.armed[ids] = False
    self.peak[ids] = 0

  def stats(self):
    contacts = int(self.contacts.sum())
    return {
      "episodes": int(self.episodes.sum()),
      "contacts": contacts,
      "at_least_target": int(self.at_least_target.sum()),
      "in_band": int(self.in_band.sum()),
      "max_peak_n": float(self.highest.max()),
      "mean_peak_on_contact_n": float(self.total_peak.sum()) / contacts
      if contacts
      else None,
    }


@dataclass(frozen=True)
class PadObjective:
  pad: PunchPad
  wrist_index: int

  def __call__(self, bodies, frames: torch.Tensor) -> torch.Tensor:
    """Return cost per second. Only the substep meter measures physical peaks."""
    pos, rot, vel, omega = bodies
    i = self.wrist_index
    # Match the distal sphere in PadAction; FK velocities are at link origins.
    arm = TIP_OFFSET_M[0] * rot[:, i, :, 0] + TIP_OFFSET_M[1] * rot[:, i, :, 1]
    centre = pos[:, i] + arm
    vx = vel[:, i, 0] + omega[:, i, 1] * arm[:, 2] - omega[:, i, 2] * arm[:, 1]
    x, y, z = self.pad.face_xyz
    depth = centre[:, 0] + TIP_RADIUS_M - x
    d2 = (centre[:, 1] - y).square() + (centre[:, 2] - z).square()

    # First reference crossing is frame 76. Align BEFORE crossing, including
    # misses, because a lateral entry behind the plane cannot load the pad.
    phase = frames.to(depth.dtype) - 79.0
    aim = (1.0 - (phase + 2.0).abs() / 8.0).relu()
    contact = (1.0 - phase.abs() / 4.0).relu()
    radial = d2 / (d2 + (0.65 * self.pad.radius_m) ** 2)
    gap2 = (-depth).relu().square()
    gap = gap2 / (gap2 + 0.04**2)

    # A soft approach gate supplies gradients close to the face. Keep excessive
    # compression costly even when the predicted hand is off the edge.
    load = self.pad.normal_load(depth, vx)
    ratio = load / self.pad.target_n
    proxy = ratio * torch.sigmoid(depth / 0.002)
    error2 = (proxy - 1.0).square()
    over2 = (ratio - 1.0 - self.pad.tolerance).relu().square()
    return (
      1.25 * aim * radial
      + contact * (0.6 * gap + 2.0 * error2 / (0.5 + error2))
      + 2.0 * over2 / (0.5 + over2)
    )


class PadAction(UfoJointPositionAction):
  """Keep the original joint command and add a reaction at the distal hand."""

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.pad = cfg.pad
    if cfg.learn_contact:
      env.pad_contact_step = torch.full(
        (env.num_envs,), -1, device=env.device, dtype=torch.long
      )
    self.enabled = True
    (self.wrist,), _ = self._entity.find_bodies("right_wrist_yaw_link")
    self.body = int(self._entity.indexing.body_ids[self.wrist])
    self.root = self._entity.indexing.root_body_id
    # G1 right_hand_collision: distal sphere centre in wrist frame, radius 35 mm.
    self.tip_offset = torch.tensor(TIP_OFFSET_M, device=env.device).expand(
      env.num_envs, -1
    )
    self.meter = PadMeter(self.pad, env.num_envs, env.cfg.decimation, env.device)
    self.tip_x = torch.zeros_like(self.meter.samples)
    self.substep = 0

  def process_actions(self, actions):
    super().process_actions(actions)
    self.substep = 0

  def apply_actions(self):
    super().apply_actions()
    env = self._env
    # MJLab forwards at control boundaries. Subsequent substeps would otherwise
    # read the preceding pre-integration pose and lag contact by one physics tick.
    if self.substep:
      env.sim.forward()
    data = env.sim.data
    b = self.body
    tip = data.xpos[:, b] + quat_apply(data.xquat[:, b], self.tip_offset)
    tip[:, 0] += TIP_RADIUS_M
    velocity = compute_velocity_from_cvel(
      tip, data.subtree_com[:, self.root], data.cvel[:, b]
    )
    local = tip - env.scene.env_origins
    force, torque = self.pad.wrench(
      local,
      velocity[:, 0],
      tip - data.xipos[:, b],
      contact=self.meter.front_contact(local),
    )
    if not self.enabled:
      force.zero_()
      torque.zero_()
    # xfrc_applied is a persistent world-frame wrench about the body's COM.
    # Always overwrite this wrist, including zero on release.
    self._entity.write_external_wrench_to_sim(
      force[:, None, :], torque[:, None, :], body_ids=[self.wrist]
    )
    load = -force[:, 0]
    self.meter.record(self.substep, load)
    self.tip_x[self.substep].copy_(local[:, 0])
    self.substep += 1
    # The environment increments the control counter after all substeps.
    # Train on compliant contact transitions, still excluding velocity jumps.
    marker = getattr(env, "pad_contact_step", env.external_velocity_step)
    marker.masked_fill_(load > 0, env.common_step_counter + 1)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    super().reset(ids)
    self.meter.reset(ids)
    self._env.sim.data.xfrc_applied[ids, self.body, :] = 0


@dataclass(kw_only=True)
class PadActionCfg(UfoJointPositionActionCfg):
  pad: PunchPad
  learn_contact: bool = False

  def build(self, env):
    return PadAction(self, env)


def configure_pad(cfg, pad, *, learn_contact=False):
  cfg.actions["joint_pos"] = PadActionCfg(
    **asdict(cfg.actions["joint_pos"]), pad=pad, learn_contact=learn_contact
  )
