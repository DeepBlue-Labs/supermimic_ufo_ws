"""Offline G1 strike detection and one-time calibration on a frozen, unloaded actor."""

from dataclasses import asdict, dataclass
from functools import lru_cache

import mujoco
import numpy as np
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from supermimic.pad_target import DEFAULT_PAD_KGF, N_PER_KGF, positive_kgf, target_band_kgf
from supermimic.tasks.punch_pad import TIP_OFFSET_M, TIP_RADIUS_M

HANDS = ("left", "right")
OFFSETS = ((TIP_OFFSET_M[0], -TIP_OFFSET_M[1], 0.0), TIP_OFFSET_M)
FPS = 50
STIFFNESS = 1000.0
DAMPING = 12.0
RADIUS = 0.12
TIME_TOLERANCE = 3.0  # 60 ms at 50 Hz


@dataclass(frozen=True)
class Strike:
  hand: str
  speed_frame: int
  contact_frame: float
  reach_frame: int
  centre_m: tuple[float, float, float]
  normal: tuple[float, float, float]  # Into the pad, opposite the wrist reaction.

  def report(self):
    return {**asdict(self), "contact_s": self.contact_frame / FPS,
            "normal": list(self.normal), "centre_m": list(self.centre_m)}


@dataclass(frozen=True)
class AutoPad:
  frames: int
  strikes: tuple[Strike, ...]
  target_kgf: float = DEFAULT_PAD_KGF

  def __post_init__(self):
    positive_kgf(self.target_kgf)

  @property
  def target_n(self):
    return self.target_kgf * N_PER_KGF

  @property
  def peak_band_n(self):
    return tuple(v * N_PER_KGF for v in target_band_kgf(self.target_kgf))

  def target_info(self):
    return dict(target_kgf=self.target_kgf, target_n=self.target_n,
                target_band_kgf=target_band_kgf(self.target_kgf))

  def windows(self):
    """Disjoint physical windows. A strike is never given another strike's load."""
    for i, event in enumerate(self.strikes):
      centre = event.contact_frame
      lo = max(1, int(np.floor(centre)) - 7)
      hi = min(self.frames - 2, max(event.reach_frame + 5, int(np.ceil(centre)) + 7))
      if i:
        lo = max(lo, int((self.strikes[i - 1].contact_frame + centre) / 2) + 1)
      if i + 1 < len(self.strikes):
        hi = min(hi, int((self.strikes[i + 1].contact_frame + centre) / 2))
      yield lo, hi


def _unit(x):
  return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


@lru_cache(maxsize=1)
def _model():
  return mujoco.MjModel.from_xml_path(str(G1_XML))


def _kinematics(path):
  # Use the same source fields as MJLab MotionLoader. Cached body poses in some
  # retargeting files are stale or absent, so never mix the two skeletons.
  model = _model()
  with np.load(path, allow_pickle=False) as clip:
    if clip["joint_names"].tolist() != [model.joint(i).name for i in range(1, model.njnt)]:
      raise ValueError("动作关节名称或顺序与 G1 训练模型不一致。")
    q = np.column_stack((clip["root_pos_w"], clip["root_quat_w"], clip["joint_pos"]))
    if (clip["fps"].item() != FPS or not np.isfinite(q).all()
        or not np.allclose(np.linalg.norm(q[:, 3:7], axis=1), 1, atol=1e-3)):
      raise ValueError("需要 50 Hz、有限数值和单位四元数 wxyz。")
  data = mujoco.MjData(model)
  pos = np.empty((len(q), model.nbody, 3))
  rot = np.empty((*pos.shape, 3))
  for t, pose in enumerate(q):
    data.qpos[:] = pose
    mujoco.mj_kinematics(model, data)
    pos[t], rot[t] = data.xpos, data.xmat.reshape(-1, 3, 3)
  return model, pos, rot


def _place(hand, speed_frame, path, normal, start, stop, target_n):
  # The static compression sets a geometric prior only. A peak is measured at
  # 2 ms in the actual simulator, never inferred from this distance.
  rho = path @ normal + TIP_RADIUS_M
  reach = start + int(rho[start:stop].argmax())
  face = rho[reach] - target_n / STIFFNESS
  lo = max(0, min(speed_frame, start) - 7)
  crossings = np.flatnonzero((rho[lo:reach] < face) & (rho[lo + 1:reach + 1] >= face))
  if not len(crossings):
    return None
  i = lo + int(crossings[-1])
  alpha = float((face - rho[i]) / (rho[i + 1] - rho[i]))
  point = path[i] + alpha * (path[i + 1] - path[i]) + normal * TIP_RADIUS_M
  return Strike(hand, int(speed_frame), i + alpha, reach, tuple(point.tolist()), tuple(normal.tolist()))


def _checked(frames, events, target_kgf=DEFAULT_PAD_KGF):
  if not events:
    raise ValueError("未检出可靠出拳，请核对动作和采样率。不会默认给右手放靶。")
  for i, event in enumerate(events):
    if i and event.contact_frame - events[i - 1].contact_frame < 6:
      raise ValueError("出拳窗口重叠，需人工核对左右手与接触时序。")
    if not 2 <= event.contact_frame < event.reach_frame < frames - 2:
      raise ValueError("缺少完整的接近或收拳段。")
  return AutoPad(frames, tuple(events), target_kgf)


def restore_pad(frames, records, target_kgf=DEFAULT_PAD_KGF):
  """Restore the frozen plane exactly, without re-running detection or the teacher."""
  events = []
  for row in records:
    normal, centre = tuple(row["normal"]), tuple(row["centre_m"])
    if (row["hand"] not in HANDS or len(normal) != 3 or len(centre) != 3
        or not np.isfinite(centre).all() or not np.isclose(np.linalg.norm(normal), 1)
        or not isinstance(row["reach_frame"], int)):
      raise ValueError("保存的自动靶参数无效。")
    events.append(Strike(row["hand"], row["speed_frame"], row["contact_frame"],
                         row["reach_frame"], centre, normal))
  return _checked(frames, events, target_kgf)


def detect_strikes(path, target_kgf=DEFAULT_PAD_KGF):
  target_kgf = positive_kgf(target_kgf)
  model, pos, rot = _kinematics(path)
  pelvis = model.body("pelvis").id
  root = pos[:, pelvis]
  heading = rot[:, pelvis, :, 0].copy()
  heading[:, 2] = 0
  heading = _unit(heading)
  events = []
  for hand, offset in zip(HANDS, OFFSETS, strict=True):
    wrist = model.body(hand + "_wrist_yaw_link").id
    shoulder = pos[:, model.body(hand + "_shoulder_pitch_link").id]
    elbow = pos[:, model.body(hand + "_elbow_link").id]
    p = pos[:, wrist] + rot[:, wrist] @ offset
    forearm = _unit(p - elbow)
    length = np.linalg.norm(p - shoulder, axis=1)
    ahead = ((p - root) * heading).sum(1)
    velocity = np.gradient(gaussian_filter1d(p, 1, axis=0), axis=0) * FPS
    relative = np.gradient(gaussian_filter1d(p - root, 1, axis=0), axis=0) * FPS
    speed = (relative * forearm).sum(1)
    for i in find_peaks(speed, height=1.0, prominence=0.8, distance=11)[0].tolist():
      if i < 6 or i + 7 >= len(p):
        continue
      before, after = slice(max(0, i - 7), i + 1), slice(i, min(i + 12, len(p)))
      extension = length[after].max()
      gain = extension - length[before].min()
      if ahead[after].max() <= 0.23 or (p[after, 2] - shoulder[after, 2]).max() <= -0.10:
        continue
      rising = (p[after, 2].max() - p[before, 2].min() > 0.28
                and velocity[after, 2].max() > 2 and forearm[after, 2].max() > 0.68
                and speed[i] > 1.7)
      if rising:
        k = i + int(velocity[after, 2].argmax())
        normal = _unit(p[min(k + 2, len(p) - 1)] - p[k - 2])
      elif extension > 0.385 and gain > 0.075 and speed[i] > 1.25:
        if extension > 0.50 and forearm[i] @ heading[0] > 0.78:
          normal = heading[0]
        else:
          delta = p[i + 2] - p[i - 3]
          delta[2] = 0
          normal = _unit(delta)
      else:
        continue
      event = _place(hand, i, p, normal, i, after.stop, target_kgf * N_PER_KGF)
      if event is None:
        raise ValueError(
          f"{hand} 第 {i} 帧附近无法为目标力度 {target_kgf:g} kgf 放靶。"
          "请核对出拳方向、可用行程和目标力度。"
        )
      events.append(event)
  return _checked(len(pos), sorted(events, key=lambda event: event.contact_frame), target_kgf)


def calibrate(nominal, fists):
  """Do not change hand/direction, or chase a later student's fist."""
  if fists.shape != (nominal.frames, 2, 3) or not np.isfinite(fists).all():
    raise ValueError("第一阶段空挥轨迹缺帧或含无效值。")
  actual = []
  for event in nominal.strikes:
    i = event.reach_frame
    position = fists[:, HANDS.index(event.hand)]
    corrected = _place(event.hand, event.speed_frame, position, np.array(event.normal),
                       max(1, i - 4), min(len(position) - 1, i + 6), nominal.target_n)
    where = f"{event.hand} 第 {i} 帧附近"
    if corrected is None:
      raise ValueError(
        f"{where}空挥未正向穿越 {nominal.target_kgf:g} kgf 对应的靶面。"
        "请检查第一阶段是否实际出拳和目标所需的压入行程。"
      )
    timing = abs(corrected.contact_frame - event.contact_frame)
    shift = np.linalg.norm(np.subtract(corrected.centre_m, event.centre_m))
    if timing > 5 or shift > 0.18:
      raise ValueError(
        f"{where}初触偏差 {timing:.2f} 帧（上限 5 帧），靶心偏移 {shift * 100:.2f} cm"
        "（上限 18 cm）。请核对第一阶段策略与动作。"
      )
    actual.append(corrected)
  return _checked(nominal.frames, actual, nominal.target_kgf)
