"""Batched, post-handoff replay for the fixed G1 chuquan_1209 simulation."""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rotation(q):
  w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
  return np.stack(
    [
      1 - 2 * (y * y + z * z),
      2 * (x * y - w * z),
      2 * (x * z + w * y),
      2 * (x * y + w * z),
      1 - 2 * (x * x + z * z),
      2 * (y * z - w * x),
      2 * (x * z - w * y),
      2 * (y * z + w * x),
      1 - 2 * (x * x + y * y),
    ],
    -1,
  ).reshape(*q.shape[:-1], 3, 3)


def heading(r):
  return np.arctan2(r[..., 1, 0], r[..., 0, 0])


def blend(frame):
  # C++ Session.cpp interpolates the previous PREPARE target over 60 ms.
  x = min((frame + 1) / 3.0, 1.0)
  return x * x * (3 - 2 * x)


@dataclass(frozen=True)
class Scenario:
  entry: int  # 0 interactive, 1 automatic, 2 reference
  speed: float = 0.0
  angle: float = 0.0  # degrees from world +X
  frame: int = 73  # after this zero-based frame
  dx: float = 0.0
  dy: float = 0.0
  dv: float = 0.0

  @property
  def score_force(self):
    return self.speed == 0.0


def conditions(rng, progress):
  """Same scenario draw for all paired policies. Strength rises to 1 m/s."""
  s = 0.65 + 0.35 * min(1.0, progress / 0.45)
  jitter = lambda: rng.uniform(-0.004, 0.004)
  entry = int(rng.integers(2))
  return [
    Scenario(0),
    Scenario(1),
    Scenario(entry, dx=jitter(), dy=jitter(), dv=rng.uniform(-0.02, 0.02)),
    Scenario(2),
    Scenario(0, s, 135),
    Scenario(1, s, 135),
    Scenario(
      entry,
      min(1.0, s * rng.uniform(0.88, 1.08)),
      135 + rng.uniform(-14, 14),
      int(rng.integers(68, 80)),
      jitter(),
      jitter(),
    ),
    Scenario(1 - entry, s, 225, int(rng.integers(70, 78))),
    Scenario(entry, rng.uniform(0.4, s), rng.uniform(0, 360), int(rng.integers(52, 88))),
  ]


def validation_cases():
  return (
    [Scenario(0), Scenario(1), Scenario(2)]
    + [Scenario(0, speed, angle) for speed in (0.5, 1.0) for angle in range(0, 360, 45)]
    + [Scenario(1, 1.0, 135), Scenario(1, 1.0, 225)]
    + [
      Scenario(entry, 0.95, angle, frame, dx)
      for entry in (0, 1)
      for angle, frame, dx in [(126, 71, -0.003), (144, 76, 0.003)]
    ]
  )


class Profile:
  def __init__(self, path):
    path = Path(path)
    self.meta = json.loads((path / "profile.json").read_text())
    if sha(path / "profile.npz") != self.meta["profile_sha256"]:
      raise ValueError("Inconsistent handoff data")
    with np.load(path / "profile.npz", allow_pickle=False) as f:
      self.entries = f["entries"]
      self.names = f["joint_names"].tolist()
      self.default, self.scale = f["default_joint_pos"], f["action_scale"]
      self.gains = np.stack([f[k] for k in ("kp", "kd", "effort_limits")]).astype("d")
      self.q = f["joint_pos"].astype(np.float32)
      self.v = f["joint_vel"].astype(np.float32)
      self.rot = rotation(f["root_quat_w"].astype("d"))
      self.pos = f["root_pos_w"].astype("d")
      self.vel = f["root_lin_vel_w"].astype("d")
    indices = np.minimum(np.arange(151)[:, None] + 5 * np.arange(10), 150)
    self.goal = np.concatenate([self.q, self.v], 1)[indices].reshape(151, 580)
    self.future = self.rot[indices, :, :2]
    if (
      self.entries.shape != (3, 100)
      or len(self.names) != 29
      or not np.isfinite(self.entries).all()
    ):
      raise ValueError("Invalid G1 deployment profile")


def compile_batch(runtime, output):
  m = Path(runtime).resolve() / "simulate/mujoco"
  subprocess.run(
    [
      "g++",
      "-std=c++17",
      "-shared",
      "-fPIC",
      "-fopenmp",
      "-O3",
      "-I" + str(m / "include"),
      str(Path(__file__).with_name("batch.cpp")),
      "-L" + str(m / "lib"),
      "-Wl,-rpath," + str(m / "lib"),
      "-lmujoco",
      "-o",
      str(output),
    ],
    check=True,
  )


class Worlds:
  def __init__(self, profile, runtime, library, capacity, threads):
    self.p = profile
    self.capacity = capacity
    lib = self.lib = ct.CDLL(str(Path(library).resolve()))
    ptr, ci, cs = ct.c_void_p, ct.c_int, ct.c_char_p
    lib.make_worlds.argtypes = [cs, ci, ci, ct.POINTER(cs), ptr, cs]
    lib.make_worlds.restype = ptr
    lib.reset_worlds.argtypes = [ptr, ci, ptr, ptr]
    lib.advance_worlds.argtypes = [ptr, ci, ptr, ptr, ptr]
    lib.release_worlds.argtypes = [ptr]
    lib.advance_worlds.restype = lib.reset_worlds.restype = lib.release_worlds.restype = (
      None
    )
    names = (cs * 29)(*(j.encode() for j in profile.names))
    scene = Path(runtime) / "assets/supermimic_g1"
    for f, h in self.p.meta["scene_files"].items():
      if sha(scene / f) != h:
        raise ValueError("Different deployment XML: " + f)
    error = ct.create_string_buffer(1024)
    self.handle = lib.make_worlds(
      str(scene / "scene_29dof.xml").encode(),
      capacity,
      threads,
      names,
      profile.gains.ctypes.data,
      error,
    )
    if not self.handle:
      raise RuntimeError(error.value.decode())

  def close(self):
    if self.handle:
      self.lib.release_worlds(self.handle)
      self.handle = None

  def roll(self, policy, scenarios, count=1):
    """Candidate-major layout. The network never receives pose, force or perturbation labels."""
    p = self.p
    entries = np.array([s.entry for s in scenarios])
    n = len(entries) * count
    if not self.handle or not 0 < n <= self.capacity:
      raise ValueError("Inactive worlds or invalid batch size")
    start = p.entries[np.tile(entries, count)].copy(order="C")
    start[:, [0, 1, 36]] += np.tile([[s.dx, s.dy, s.dv] for s in scenarios], (count, 1))
    pushes = {}
    for i, s in enumerate(scenarios):
      if s.speed:
        angles = np.deg2rad(s.angle)
        delta = pushes.setdefault(s.frame, np.zeros((n, 2), "d"))
        delta[i :: len(entries)] = s.speed * np.array([np.cos(angles), np.sin(angles)])
    state = np.empty((n, 77), "d")
    self.lib.reset_worlds(self.handle, n, start.ctypes.data, state.ctypes.data)
    yaw = heading(rotation(start[:, 3:7])) - heading(p.rot[0])
    zero = np.zeros(n)
    align = rotation(np.stack([np.cos(yaw / 2), zero, zero, np.sin(yaw / 2)], 1))
    last = (start[:, 7:36].astype("f") - p.default) / p.scale
    hist = np.empty((n, 4, 93), "f")
    goal = np.empty((n, 640), "f")
    log = np.empty((151, n, 77), "d")
    actions = np.empty((151, n, 29), "f")
    for i in range(151):
      r = rotation(state[:, 3:7])
      hist[:, :3] = hist[:, 1:].copy()
      hist[:, 3, :3] = -r[:, 2]
      hist[:, 3, 3:6] = state[:, 39:42]
      hist[:, 3, 6:35] = state[:, 7:36].astype("f") - p.default
      hist[:, 3, 35:64] = state[:, 42:71]
      hist[:, 3, 64:] = last
      if not i:
        hist[:, :3] = hist[:, 3:4]
      goal[:, :580] = p.goal[i]
      rel = r.swapaxes(-1, -2) @ align
      goal[:, 580:] = (rel[:, None] @ p.future[i]).reshape(n, 60)
      last = policy(hist, goal, i)
      if last.shape != (n, 29) or not np.isfinite(last).all():
        raise ValueError("Invalid policy action")
      actions[i] = last
      target = (p.default + p.scale * last).astype("d", order="C")
      if i < 2:
        target = (1 - blend(i)) * start[:, 71:] + blend(i) * target
      delta = pushes.get(i)
      self.lib.advance_worlds(
        self.handle,
        n,
        target.ctypes.data,
        delta.ctypes.data if delta is not None else None,
        state.ctypes.data,
      )
      log[i] = state
    if not np.isfinite(log).all():
      raise RuntimeError("Non-finite MuJoCo state")
    return log, actions, align
