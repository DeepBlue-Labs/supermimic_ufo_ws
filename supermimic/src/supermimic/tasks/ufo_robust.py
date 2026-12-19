"""UFO domain randomization and motion-aligned push recovery for SuperMimic.

Source: Roboparty/UFO commit 4f1a6f6d31a8e62fb0baef6c7ad0b110d7c3fb82,
configs/env.yaml and ufo/envs/{config,core,rewards}.py.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import mjlab.envs.mdp as mdp
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers import EventTermCfg, RewardTermCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg

from supermimic.utils.tracking_reward import motion_start_mask

from .env_cfgs import gencoord_env_cfg


class UfoJointPositionAction(JointPositionAction):
  """UFO core._mjlab_action_input in physical joint-target units.

  Keep the nominal action offset unchanged for ONNX export. Random offsets are
  training-only context, and never become a permanent deployment calibration.
  """

  def __init__(self, cfg: JointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.default_dof_pos_offset = torch.zeros_like(self._entity.data.joint_pos)

  def apply_actions(self) -> None:
    ids = self.target_ids
    target = (
      self._processed_actions
      + self.default_dof_pos_offset[:, ids]
      - self._entity.data.encoder_bias[:, ids]
    )
    self._entity.set_joint_position_target(target, joint_ids=ids)

  def seed_hold_action_history(
    self, env_ids: torch.Tensor | slice | None = None
  ) -> None:
    """Seed action history with the raw command that holds the reset pose.

    MJLab normally resets all three action-history buffers to zero. For a
    default-offset position controller, zero is a different physical target
    from the pose just written by the motion reset. That creates an artificial
    first-frame command step and an out-of-distribution ``last_action`` sensor.
    """
    ids = slice(None) if env_ids is None else env_ids
    target_ids = self.target_ids
    desired_processed = (
      self._entity.data.joint_pos[ids][:, target_ids]
      - self.default_dof_pos_offset[ids][:, target_ids]
      + self._entity.data.encoder_bias[ids][:, target_ids]
    )
    offset = self._offset if isinstance(self._offset, float) else self._offset[ids]
    scale = self._scale if isinstance(self._scale, float) else self._scale[ids]
    raw = (desired_processed - offset) / scale
    processed = raw * scale + offset
    if hasattr(self, "_clip"):
      clip = self._clip[ids]
      processed = torch.clamp(processed, min=clip[:, :, 0], max=clip[:, :, 1])

    self._raw_actions[ids] = raw
    self._processed_actions[ids] = processed

    manager = self._env.action_manager
    action_slice = slice(None)
    if manager._action.shape[1] != raw.shape[1]:
      start = 0
      for term in manager._terms.values():
        stop = start + term.action_dim
        if term is self:
          action_slice = slice(start, stop)
          break
        start = stop
      else:
        raise RuntimeError("UFO action term is not registered with its manager")
    for history in (
      manager._action,
      manager._prev_action,
      manager._prev_prev_action,
    ):
      history[ids, action_slice] = raw


@dataclass(kw_only=True)
class UfoJointPositionActionCfg(JointPositionActionCfg):
  def build(self, env: ManagerBasedRlEnv) -> UfoJointPositionAction:
    return UfoJointPositionAction(self, env)


def ground_height_offset(
  foot_heights: torch.Tensor,
  *,
  target_height: float,
  max_correction: float,
) -> torch.Tensor:
  """Return a bounded root-height correction from early stance-foot heights.

  ``foot_heights`` is ``(frames, feet)``. Taking the lower foot per frame makes
  the calibration robust to motions that begin while the other foot is lifting;
  the temporal median rejects one-frame capture noise.
  """
  if foot_heights.ndim != 2 or foot_heights.shape[0] == 0:
    raise ValueError("foot_heights must be a non-empty (frames, feet) tensor")
  stance_height = foot_heights.amin(dim=1).median()
  return torch.clamp(
    foot_heights.new_tensor(target_height) - stance_height,
    min=-max_correction,
    max=max_correction,
  )


class GroundAlignedMotionCommand(MotionCommand):
  """Calibrate each clip's root height to the G1 stance-contact geometry."""

  cfg: GroundAlignedMotionCommandCfg

  def __init__(self, cfg: GroundAlignedMotionCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    try:
      foot_indices = torch.tensor(
        [cfg.body_names.index(name) for name in cfg.ground_body_names],
        device=self.device,
        dtype=torch.long,
      )
    except ValueError as exc:
      raise ValueError(
        "ground_body_names must be included in the tracked motion body_names"
      ) from exc

    offsets: list[torch.Tensor] = []
    clip_start = 0
    for clip_end_tensor in self.motion.motion_ends:
      clip_end = int(clip_end_tensor.item())
      calibration_end = min(clip_start + cfg.ground_calibration_frames, clip_end)
      frames = torch.arange(clip_start, calibration_end, device=self.device)
      body_pos_w = self.motion.body_state(frames)[0]
      offset = ground_height_offset(
        body_pos_w[:, foot_indices, 2],
        target_height=cfg.ground_target_height,
        max_correction=cfg.ground_max_correction,
      )
      self.motion.root_pos_w[clip_start:clip_end, 2].add_(offset)
      offsets.append(offset)
      clip_start = clip_end

    self.ground_height_offsets = torch.stack(offsets)
    (
      self._body_pos_w,
      self._body_quat_w,
      self._body_lin_vel_w,
      self._body_ang_vel_w,
    ) = self._body_state(self.time_steps)
    offsets_mm = self.ground_height_offsets * 1000.0
    print(
      "[INFO] Ground-aligned motion root heights: "
      f"clips={len(offsets)}, correction_mm="
      f"{offsets_mm.min().item():.1f}/"
      f"{offsets_mm.median().item():.1f}/"
      f"{offsets_mm.max().item():.1f} (min/median/max)"
    )

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    extras = super().reset(env_ids)
    # CommandManager resets after ActionManager. Seed here, after the final
    # motion resample has written qpos, so the hold target cannot go stale.
    action = self._env.action_manager.get_term("joint_pos")
    if not isinstance(action, UfoJointPositionAction):
      raise TypeError("Ground-aligned UFO motion requires UfoJointPositionAction")
    action.seed_hold_action_history(env_ids)
    return extras


@dataclass(kw_only=True)
class GroundAlignedMotionCommandCfg(MotionCommandCfg):
  ground_body_names: tuple[str, ...] = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
  )
  ground_target_height: float = 0.03
  ground_calibration_frames: int = 5
  ground_max_correction: float = 0.05

  def build(self, env: ManagerBasedRlEnv) -> GroundAlignedMotionCommand:
    return GroundAlignedMotionCommand(self, env)


def randomize_default_position(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  offset_range: tuple[float, float] = (-0.02, 0.02),
) -> None:
  """UFO core._randomize_default_dof_pos_offset; resample at each reset."""
  term = env.action_manager.get_term("joint_pos")
  ids = slice(None) if env_ids is None else env_ids
  term.default_dof_pos_offset[ids] = torch.empty_like(
    term.default_dof_pos_offset[ids]
  ).uniform_(*offset_range)


def joint_position_observation(env: ManagerBasedRlEnv) -> torch.Tensor:
  """UFO dof_pos observation: q - (nominal_q + random_default_offset)."""
  robot = env.scene["robot"]
  offset = env.action_manager.get_term("joint_pos").default_dof_pos_offset
  return robot.data.joint_pos - robot.data.default_joint_pos - offset


def initial_state_noise_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  pose_range: dict[str, tuple[float, float]],
  velocity_range: dict[str, tuple[float, float]],
  joint_position_range: tuple[float, float],
  warmup_steps: int = 1000,
  full_steps: int = 10000,
) -> None:
  """Ramp reset-state noise from the UFO nominal start to full recovery noise.

  UFO's source configuration multiplies all reset-state noise by a default
  ``noise_to_initial_level=0``. SuperMimic instead resets directly with the
  configured ranges. Starting at zero preserves the source's learnable nominal
  transition; the linear ramp then spends the second half of a 20k-step run at
  the complete SuperMimic perturbation range instead of hiding that disturbance.
  """
  del env_ids
  if full_steps <= warmup_steps:
    raise ValueError("full_steps must be greater than warmup_steps")
  progress = (float(env.common_step_counter) - warmup_steps) / (
    full_steps - warmup_steps
  )
  scale = min(max(progress, 0.0), 1.0)

  def scaled(
    ranges: dict[str, tuple[float, float]],
  ) -> dict[str, tuple[float, float]]:
    return {key: (low * scale, high * scale) for key, (low, high) in ranges.items()}

  motion_cfg = env.command_manager.get_term("motion").cfg
  motion_cfg.pose_range = scaled(pose_range)
  motion_cfg.velocity_range = scaled(velocity_range)
  motion_cfg.joint_position_range = tuple(
    value * scale for value in joint_position_range
  )


class UfoPenaltyCurriculum(ManagerTermBase):
  """UFO core's episode-length EMA and multiplicative penalty curriculum.

  The scalar is a tensor so the real rewards and compiled differentiable reward
  both consume the same live value. Episode lengths are measured before reset.
  """

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    env.ufo_penalty_scale = torch.tensor(0.1, device=env.device)
    env.ufo_average_episode_length = torch.tensor(0.0, device=env.device)

  def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    lengths = env.episode_length_buf[ids]
    # Explicit initialization resets are not completed episodes.
    lengths = lengths[lengths > 0]
    if lengths.numel() == 0:
      return
    ratio = min(lengths.numel() / 10000.0, 1.0)
    average = env.ufo_average_episode_length
    average.lerp_(lengths.float().mean(), ratio)
    factor = torch.where(average < 40.0, 1.0 - 1e-5, 1.0)
    factor = torch.where(average > 42.0, 1.0 + 1e-5, factor)
    # UFO applies one multiplicative update whenever reset_finished is called.
    # MJLab can batch thousands of simultaneous motion-end resets into one event,
    # which otherwise makes the curriculum depend on vectorization and nearly
    # freezes it for 4096-env training. Compose the per-completed-env updates.
    factor = factor.pow(lengths.numel())
    env.ufo_penalty_scale.mul_(factor).clamp_(0.0, 1.0)


def action_rate_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
  return mdp.action_rate_l2(env) * env.ufo_penalty_scale


def joint_limit_penalty(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  return mdp.joint_pos_limits(env, asset_cfg=asset_cfg) * env.ufo_penalty_scale


def startup_joint_velocity_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  startup_frames: int,
) -> torch.Tensor:
  """Bounded velocity-tracking error during every clip's reset transient."""
  command = env.command_manager.get_term(command_name)
  error = torch.mean((command.robot_joint_vel - command.joint_vel) ** 2, dim=-1)
  active = motion_start_mask(
    command.motion.motion_ends, command.time_steps, startup_frames
  )
  return (1.0 - torch.exp(-error / std**2)) * active


def motion_joint_position_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  """Track every commanded joint, including visually underconstrained wrists."""
  command = env.command_manager.get_term(command_name)
  error = torch.mean((command.robot_joint_pos - command.joint_pos) ** 2, dim=-1)
  return torch.exp(-error / std**2)


def motion_joint_velocity_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  """Reward full-clip joint velocity tracking instead of only reset stability."""
  command = env.command_manager.get_term(command_name)
  error = torch.mean((command.robot_joint_vel - command.joint_vel) ** 2, dim=-1)
  return torch.exp(-error / std**2)


def ufo_robust_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Port UFO's enabled G1 DR defaults while retaining SuperMimic tracking."""
  cfg = gencoord_env_cfg(play=play)
  motion_cfg = cfg.commands["motion"]
  cfg.commands["motion"] = GroundAlignedMotionCommandCfg(
    **{field.name: getattr(motion_cfg, field.name) for field in fields(motion_cfg)}
  )
  # ``play=True`` in the upstream task removes root reset noise. Robust playback
  # is an evaluation of the training distribution, so restore the same ranges
  # instead of making recordings look stable by silently disabling disturbances.
  if play:
    training_motion_cfg = gencoord_env_cfg(play=False).commands["motion"]
    cfg.commands["motion"].pose_range = dict(training_motion_cfg.pose_range)
    cfg.commands["motion"].velocity_range = dict(training_motion_cfg.velocity_range)
    cfg.commands[
      "motion"
    ].joint_position_range = training_motion_cfg.joint_position_range
  # UFO uses physical default-position offsets, not an extra encoder-bias DR.
  cfg.events.pop("encoder_bias")
  cfg.events.pop("foot_friction")
  cfg.events["base_com"].params["ranges"] = {axis: (-0.02, 0.02) for axis in range(3)}
  cfg.events["ufo_link_mass"] = EventTermCfg(
    func=dr.body_mass,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
      "operation": "scale",
      "ranges": (0.95, 1.05),
    },
  )
  # Match UFO's mass_scale_inertia=false default, rather than silently changing
  # its physics. The upstream mjlab mass-only warning remains visible.
  cfg.events["ufo_friction"] = EventTermCfg(
    func=dr.geom_friction,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=".*"),
      "operation": "abs",
      "axes": [0],
      "ranges": (0.5, 1.25),
    },
  )
  cfg.actions["joint_pos"] = UfoJointPositionActionCfg(
    **asdict(cfg.actions["joint_pos"])
  )
  cfg.events["ufo_default_pos"] = EventTermCfg(
    func=randomize_default_position,
    mode="reset",
    params={"offset_range": (-0.02, 0.02)},
  )
  cfg.events["ufo_penalty_curriculum"] = EventTermCfg(
    func=UfoPenaltyCurriculum, mode="reset"
  )
  if not play:
    motion_cfg = cfg.commands["motion"]
    cfg.events["ufo_initial_state_noise_curriculum"] = EventTermCfg(
      func=initial_state_noise_curriculum,
      mode="reset",
      params={
        "pose_range": dict(motion_cfg.pose_range),
        "velocity_range": dict(motion_cfg.velocity_range),
        "joint_position_range": motion_cfg.joint_position_range,
        "warmup_steps": 1000,
        "full_steps": 10000,
      },
    )
  cfg.observations["actor"].terms["joint_pos"].func = joint_position_observation
  cfg.observations["actor"].terms["joint_pos"].params = {}
  cfg.scene.entities["robot"].articulation.soft_joint_pos_limit_factor = 0.95
  cfg.rewards["action_rate_l2"].func = action_rate_penalty
  # UFO's FB/TeCH policies use -0.1 for this auxiliary reward. The standalone
  # env.yaml value (-0.5) is too strong when combined with SuperMimic's dense
  # tracking objective and makes fast reference changes lag behind.
  cfg.rewards["action_rate_l2"].weight = -0.1
  cfg.rewards["joint_limit"].func = joint_limit_penalty
  cfg.rewards["joint_limit"].weight = -10.0
  cfg.rewards["motion_joint_pos"] = RewardTermCfg(
    func=motion_joint_position_error_exp,
    weight=1.0,
    params={"command_name": "motion", "std": 0.15},
  )
  cfg.rewards["motion_joint_vel"] = RewardTermCfg(
    func=motion_joint_velocity_error_exp,
    weight=0.5,
    params={"command_name": "motion", "std": 0.5},
  )
  cfg.rewards["startup_joint_velocity"] = RewardTermCfg(
    func=startup_joint_velocity_penalty,
    weight=-2.0,
    params={
      "command_name": "motion",
      "std": 1.0,
      "startup_frames": 15,
    },
  )
  cfg.events["push_robot"] = EventTermCfg(
    func=mdp.push_by_setting_velocity,
    mode="interval",
    interval_range_s=(1.0, 3.0),
    params={
      "velocity_range": {
        axis: (-0.5, 0.5) for axis in ("x", "y", "roll", "pitch", "yaw")
      }
    },
  )
  return cfg


@dataclass(frozen=True)
class PushPlan:
  frames: int
  peak: int
  probe: tuple[int, float, float] | None = None  # step, world dx/dt, dy/dt
  warmup: int = 1000
  full: int = 12000
  probability: float = 0.75
  max_speed: float = 0.50
  max_angular: float = 0.50
  first: int = 8
  recovery_steps: int = 25

  @property
  def last(self):
    # Reset already advances to frame 1. The motion-end step cannot be used.
    return self.frames - 2 - self.recovery_steps

  def __post_init__(self):
    if not 8 <= self.first <= self.peak <= self.last or self.recovery_steps < 1:
      raise ValueError("Need a valid peak and enough frames for recovery")
    if not 0 <= self.warmup < self.full or not 0 <= self.probability <= 1:
      raise ValueError("Invalid curriculum or probability")
    if not (0 < self.max_speed < math.inf and 0 <= self.max_angular < math.inf):
      raise ValueError("Invalid velocity limits")
    if self.probe is not None:
      t, vx, vy = self.probe
      if not self.first <= t <= self.last or not math.isfinite(math.hypot(vx, vy)):
        raise ValueError("Invalid evaluation probe")

  def sample(self, n, step, device):
    """Draw once per reset so young and old environments keep distinct plans."""
    when = torch.full((n,), -1, device=device, dtype=torch.long)
    delta = torch.zeros(n, 6, device=device)
    if self.probe is not None:
      t, vx, vy = self.probe
      when.fill_(t)
      delta[:, 0], delta[:, 1] = vx, vy
    elif step >= self.warmup:
      progress = min(1.0, (step - self.warmup) / (self.full - self.warmup))
      scale = 0.24 + 0.76 * progress
      u = torch.rand((n, 6), device=device)
      enabled = u[:, 0] < self.probability * (0.5 + 0.5 * progress)
      # One third near the fastest feasible movement, the rest across the clip.
      lo, hi = max(self.first, self.peak - 5), min(self.last, self.peak + 5)
      near = lo + (u[:, 2] * (hi - lo + 1)).long()
      broad = self.first + (u[:, 2] * (self.last - self.first + 1)).long()
      when = torch.where(enabled, torch.where(u[:, 1] < 1 / 3, near, broad), when)
      angle = u[:, 3] * math.tau
      speed = (0.5 + 0.5 * u[:, 4]) * self.max_speed * scale
      delta[:, 0] = speed * angle.cos()
      delta[:, 1] = speed * angle.sin()
      delta[:, 3:].uniform_(-1, 1).mul_(self.max_angular * scale)
      delta[:, 3:] *= u[:, 5:] < 0.5
      delta *= enabled[:, None]
    return when, delta


class MotionPush:
  """MJLab step event, run after termination checks and before auto-reset."""

  def __init__(self, cfg, env):
    self.plan = cfg.params["plan"]
    self.env = env
    env.external_velocity_step = torch.full(
      (env.num_envs,), -1, dtype=torch.long, device=env.device
    )
    self.when = torch.full_like(env.external_velocity_step, -1)
    self.delta = torch.zeros(env.num_envs, 6, device=env.device)
    self.count = torch.zeros_like(self.when)
    self.before_1s = torch.zeros_like(self.when)
    self.near_peak = torch.zeros_like(self.when)
    self.applied_step = torch.full_like(self.when, -1)

  def stats(self):
    """Cumulative, actually applied disturbances. Phase groups may overlap."""
    return {
      "pushes": int(self.count.sum()),
      "before_1s": int(self.before_1s.sum()),
      "near_peak": int(self.near_peak.sum()),
    }

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    n = self.when[ids].numel()
    self.when[ids], self.delta[ids] = self.plan.sample(
      n, self.env.common_step_counter, self.env.device
    )

  def __call__(self, env, env_ids, plan):
    from mjlab.utils.lab_api.math import quat_apply_inverse

    due = (env.episode_length_buf == self.when) & ~env.reset_buf.bool()
    ids = due.nonzero(as_tuple=True)[0]
    if not ids.numel():
      return
    # This callback precedes sim.forward(). Derived cvel still describes the
    # previous substep. Add to live qvel so even a sham is exactly a no-op.
    index = env.scene["robot"].indexing
    data = env.sim.data
    change = self.delta[ids]
    quat = data.qpos[ids[:, None], index.free_joint_q_adr[3:7]]
    # Free joint linear velocity is world-frame, angular velocity body-frame.
    change[:, 3:] = quat_apply_inverse(quat, change[:, 3:])
    data.qvel[ids[:, None], index.free_joint_v_adr] += change
    self.applied_step[ids] = env.common_step_counter
    # The runner holds a reference to this tensor. Never replace it on reset.
    if self.plan.probe is None or self.plan.probe[1:] != (0.0, 0.0):
      env.external_velocity_step[ids] = env.common_step_counter
      self.count[ids] += 1
      self.before_1s[ids] += self.when[ids] < 50
      self.near_peak[ids] += (self.when[ids] - self.plan.peak).abs() <= 5


def motion_plan(path: Path, iterations: int) -> PushPlan:
  """Inspect the single NPZ used by the start-aligned training job."""
  if iterations < 2 or path.suffix != ".npz" or not path.is_file():
    raise ValueError("Expected one motion .npz and at least two iterations")
  with np.load(path, allow_pickle=False) as data:
    frames = len(data["joint_pos"])
    if data["fps"].item() != 50 or frames < 35:
      raise ValueError("Expected a 50 Hz motion with at least 35 frames")
    if len(data["joint_names"]) != 29:
      raise ValueError("Expected the G1 joint list")
    for key, width in (
      ("joint_pos", 29),
      ("joint_vel", 29),
      ("root_pos_w", 3),
      ("root_quat_w", 4),
      ("root_lin_vel_w", 3),
      ("root_ang_vel_w", 3),
    ):
      array = data[key]
      if array.shape != (frames, width) or not np.isfinite(array).all():
        raise ValueError(f"Invalid {key} in {path}")
    plan = PushPlan(frames, 8, warmup=iterations // 20, full=iterations * 3 // 5)
    velocities = data["joint_vel"][plan.first : plan.last + 1]
    peak = plan.first + int(np.argmax(np.linalg.norm(velocities, axis=1)))
    return replace(plan, peak=peak)


def configure_motion(cfg, path, plan):
  cmd = cfg.commands["motion"]
  cmd.motion_file = str(path)
  cmd.ground_target_height = 0.035
  cmd.sampling_mode = "start"
  cmd.resampling_time_range = (1e9, 1e9)
  cfg.episode_length_s = max(cfg.episode_length_s, plan.frames / 50 + 2)
  cfg.events["push_robot"] = EventTermCfg(
    func=MotionPush, mode="step", params={"plan": plan}
  )
