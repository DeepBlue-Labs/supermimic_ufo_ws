"""Stage two only. The simulator measures loads, the world model estimates gradients."""

from dataclasses import asdict, dataclass

import torch
from mjlab.entity.data import compute_velocity_from_cvel
from mjlab.utils.lab_api.math import quat_apply

from supermimic.pad_target import TOLERANCE
from supermimic.tasks.pad_plan import (
  DAMPING, FPS, HANDS, OFFSETS, RADIUS, STIFFNESS, TIME_TOLERANCE, AutoPad,
)
from supermimic.tasks.punch_pad import TIP_RADIUS_M, PadMeter
from supermimic.tasks.ufo_robust import UfoJointPositionAction, UfoJointPositionActionCfg


class Schedule:
  """Index by each replica's own motion frame, including after partial resets."""

  def __init__(self, pad, device):
    self.index = torch.full((pad.frames,), -1, dtype=torch.long, device=device)
    self.hand = torch.zeros_like(self.index)
    self.geometry = torch.zeros((pad.frames, 7), device=device)
    for i, (event, (lo, hi)) in enumerate(zip(pad.strikes, pad.windows(), strict=True)):
      window = slice(lo, hi + 1)
      self.index[window] = i
      self.hand[window] = HANDS.index(event.hand)
      self.geometry[window] = torch.tensor(
        [*event.normal, *event.centre_m, event.contact_frame], device=device
      )

  def lookup(self, frames):
    geom = self.geometry[frames]
    return self.index[frames], self.hand[frames], geom[:, :3], geom[:, 3:6], geom[:, 6]


def contact_step(tip, velocity, normal, centre, active, armed):
  """One-sided disk. Entering from behind or sliding in past the rim gives no load."""
  delta = tip - centre
  depth = (delta * normal).sum(-1)
  radius_sq = (delta - normal * depth[:, None]).square().sum(-1)
  contact = active & armed & (depth > 0) & (radius_sq <= RADIUS**2)
  armed = active & ((depth <= 0) | contact)
  speed = (velocity * normal).sum(-1)
  load = torch.where(contact, (STIFFNESS * depth + DAMPING * speed).relu(), 0.0)
  return load, armed, depth, radius_sq


class AutoPadAction(UfoJointPositionAction):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.pad, self.training, self.enabled = cfg.pad, cfg.training, True
    self.schedule = Schedule(self.pad, env.device)
    self.wrists, _ = self._entity.find_bodies(
      [hand + "_wrist_yaw_link" for hand in HANDS], preserve_order=True
    )
    self.wrists = torch.tensor(self.wrists, device=env.device)
    self.body = self._entity.indexing.body_ids[self.wrists]
    self.root = self._entity.indexing.root_body_id
    self.offsets = torch.tensor(OFFSETS, device=env.device)
    self.lanes = torch.arange(env.num_envs, device=env.device)
    self.meter = PadMeter(self.pad, env.num_envs, env.cfg.decimation, env.device)
    self.event = torch.full_like(self.lanes, -1)
    self.peak = torch.zeros_like(self.meter.peak)
    self.off_time = torch.zeros_like(self.meter.armed)
    env.pad_contact_step = torch.full_like(self.lanes, -1)
    # Pre-step data for replay only. No extra channels enter the actor or the
    # pretrained dynamics. Keep this snapshot intact through an auto-reset.
    env.auto_pad_state = torch.zeros((env.num_envs, 6), device=env.device)

  def process_actions(self, actions):
    super().process_actions(actions)
    env = self._env
    frames = env.command_manager.get_term("motion").time_steps
    self.substep = 0
    event, hand, self.normal, self.centre, at = self.schedule.lookup(frames)
    self.phase = frames - 1 - at
    self.bodies = self.body[hand]
    self.tip_offset = self.offsets[hand]
    self.select = torch.stack((hand == 0, hand == 1), dim=1).unsqueeze(-1)
    loaded = torch.full_like(self.meter.armed, self.enabled)
    pushed = torch.zeros_like(loaded)
    if self.training:
      # Rotate free trials between episodes, including with a single replica.
      loaded &= (self.lanes + self.meter.episodes) % 4 != 3
      pushed = env.event_manager.get_term_cfg("push_robot").func.when >= 0
    env.auto_pad_state.copy_(torch.stack(
      (loaded, pushed, self.event, self.meter.armed, self.peak, self.off_time), dim=1
    ))
    self.active = loaded & (event >= 0)
    self.off_time &= self.event == event
    self.meter.armed &= self.event == event
    self.peak.masked_fill_(self.event != event, 0)
    self.event.copy_(event)

  def apply_actions(self):
    super().apply_actions()
    env = self._env
    if self.substep:
      env.sim.forward()
    data = env.sim.data
    rows = self.lanes, self.bodies
    tip = data.xpos[rows] + quat_apply(data.xquat[rows], self.tip_offset) + TIP_RADIUS_M * self.normal
    velocity = compute_velocity_from_cvel(tip, data.subtree_com[:, self.root], data.cvel[rows])[:, :3]
    load, armed, _, _ = contact_step(
      tip - env.scene.env_origins, velocity, self.normal, self.centre, self.active, self.meter.armed
    )
    first = (self.peak == 0) & (load > 0)
    phase = self.phase + self.substep / env.cfg.decimation
    self.off_time |= first & (phase.abs() > TIME_TOLERANCE)
    self.meter.armed.copy_(armed)
    self.peak.copy_(torch.maximum(self.peak, load))
    force = -self.normal * load[:, None]
    torque = torch.cross(tip - data.xipos[rows], force, dim=-1)
    # Always clear the inactive wrist. External MuJoCo wrenches persist.
    self._entity.write_external_wrench_to_sim(
      force[:, None] * self.select, torque[:, None] * self.select, body_ids=self.wrists
    )
    self.meter.record(self.substep, load)
    self.substep += 1
    env.pad_contact_step.masked_fill_(load > 0, env.common_step_counter + 1)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    super().reset(ids)
    self.meter.reset(ids)
    self.event[ids], self.peak[ids], self.off_time[ids] = -1, 0, False
    for body in self.body:
      self._env.sim.data.xfrc_applied[ids, body, :] = 0


@dataclass(kw_only=True)
class AutoPadActionCfg(UfoJointPositionActionCfg):
  pad: AutoPad
  training: bool

  def build(self, env):
    return AutoPadAction(self, env)


def configure_auto_pad(cfg, pad, training):
  cfg.actions["joint_pos"] = AutoPadActionCfg(
    **asdict(cfg.actions["joint_pos"]), pad=pad, training=training
  )


def arm_indices(names):
  return [[names.index(hand + "_" + link + "_link") for hand in HANDS]
          for link in ("wrist_yaw", "elbow", "shoulder_roll")]


def _bounded(cost):
  return cost / (1.0 + cost)


def _peak_cost(ratio):
  # Aim a quarter of the way into the allowed band. Penalize overloads as well as misses.
  error = (ratio - (1 + TOLERANCE / 4)) / 0.25
  overload = (ratio - (1 + TOLERANCE)).relu() / 0.15
  return _bounded(error.square()) + _bounded(overload.square())


class AutoPadObjective:
  """Add to the ordinary NPZ tracking reward, without changing its targets."""

  def __init__(self, pad, reference, names, device):
    self.schedule = Schedule(pad, device)
    self.target_n = pad.target_n
    self.wrist, self.elbow, self.shoulder = (
      torch.tensor(indices, device=device) for indices in arm_indices(names)
    )
    self.offsets = torch.tensor(OFFSETS, device=device)
    self.ref = torch.as_tensor(reference, device=device, dtype=torch.float32)
    self.ref_v = torch.gradient(self.ref[:, 0], dim=0)[0] * FPS
    self.sides = torch.arange(2, device=device)

  def begin_rollout(self, state):
    loaded, pushed, event, armed, peak, off_time = state.unbind(-1)
    self.off_time = off_time.bool()
    self.loaded, self.pushed = loaded.bool(), pushed.bool()
    self.event, self.armed, self.peak = event.long(), armed.bool(), peak

  def __call__(self, bodies, frames):
    pos, rot, vel, omega = bodies
    event, hand, normal, centre, at = self.schedule.lookup(frames)
    same = event == self.event
    active = self.loaded & (event >= 0)
    autonomous = active & ~self.pushed
    select = hand[:, None] == self.sides
    arm = (rot[:, self.wrist] * self.offsets[:, None, :]).sum(-1)
    fists = pos[:, self.wrist] + arm
    velocity = vel[:, self.wrist] + torch.cross(omega[:, self.wrist], arm, dim=-1)
    tip = (fists * select[..., None]).sum(1) + TIP_RADIUS_M * normal
    speed = (velocity * select[..., None]).sum(1)
    load, self.armed, depth, radius_sq = contact_step(
      tip, speed, normal, centre, active, self.armed & same
    )
    previous = torch.where(same, self.peak, 0.0)
    self.event, self.peak = event, torch.maximum(load, previous)
    # Potential difference telescopes within each strike. Holding pressure
    # gives no additional force bonus, and a later overload loses earlier credit.
    peak_delta = _peak_cost(self.peak / self.target_n) - _peak_cost(previous / self.target_n)
    phase = frames - at
    first = (previous == 0) & (load > 0)
    self.off_time = (self.off_time & same) | (first & (phase.abs() > TIME_TOLERANCE))
    peak_delta = torch.where(self.off_time, peak_delta.relu(), peak_delta)
    aim = (1 - (phase + 1).abs() / 5).relu()
    guide = _bounded(radius_sq / 0.065**2) + _bounded((-depth).relu().square() / 0.04**2)

    # [frame, fist/wrist/elbow/shoulder, side, xyz] in environment coordinates.
    ref = self.ref[frames]
    contact = load > 0
    axis = normal[:, None] * (contact[:, None] & select)[..., None]

    def match(delta, scale):
      # Only the normal component of the striking hand may slow under contact.
      delta = delta - 0.8 * axis * (axis * delta).sum(-1, keepdim=True)
      return _bounded(delta.square().sum(-1) / scale**2).sum(-1)

    path = (
      1.6 * match(fists - ref[:, 0], 0.035)
      + 0.6 * match(velocity - self.ref_v[frames], 0.65)
      + 0.5 * match(pos[:, self.wrist] - ref[:, 1], 0.04)
      + 0.5 * match(pos[:, self.elbow] - ref[:, 2], 0.045)
      + 0.7 * match(fists - pos[:, self.shoulder] - (ref[:, 0] - ref[:, 3]), 0.04)
    )
    return torch.where(self.pushed, 0.35 * path, path) + torch.where(
      autonomous, 2.0 * peak_delta + 0.3 * aim * guide, 0.0
    )
