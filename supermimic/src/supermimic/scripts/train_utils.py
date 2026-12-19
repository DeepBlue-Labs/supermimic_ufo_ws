"""Shared utilities for training scripts."""

from __future__ import annotations

import random
from contextlib import contextmanager

import numpy as np
import torch
import wandb
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends

from supermimic.utils.wandb_artifacts import download_artifact_cached


def download_registry_motions(registry_name: str | None) -> str | list[str] | None:
  """Download motion files from W&B registry artifacts.

  Supports comma-separated registry names for multi-motion.
  Returns a single path string if one motion, a list if multiple, or None.
  """
  if not registry_name:
    return None

  names = [n.strip() for n in registry_name.split(",")]
  api = wandb.Api()

  paths = []
  for name in names:
    if ":" not in name:
      name = name + ":latest"
    artifact = api.artifact(name)
    paths.append(str(download_artifact_cached(artifact) / "motion.npz"))

  print(f"[INFO] Loaded {len(paths)} motion(s)")
  return paths if len(paths) > 1 else paths[0]


def setup_device(device: str | None = None) -> str:
  """Configure torch backends and resolve device."""
  configure_torch_backends()
  return device or ("cuda:0" if torch.cuda.is_available() else "cpu")


def create_env(
  env_cfg: ManagerBasedRlEnvCfg, num_envs: int, device: str
) -> RslRlVecEnvWrapper:
  """Set ``env_cfg.scene.num_envs`` and build a wrapped RL environment."""
  env_cfg.scene.num_envs = num_envs
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  return RslRlVecEnvWrapper(env)


def verify_updates(first, last):
  """Verify trainable weight matrices, ignoring normalization buffers."""
  changes = {}
  for model in ("world_model", "actor", "critic"):
    before, after = [
      torch.load(folder / f"{model}.pt", map_location="cpu", weights_only=True)
      for folder in (first, last)
    ]
    if model == "world_model":
      before, after = before["dynamics"], after["dynamics"]
    weights = [
      key for key, value in before.items()
      if key.endswith(".weight") and value.ndim == 2
    ]
    if not weights or before.keys() != after.keys():
      raise ValueError(f"Unexpected {model} checkpoint schema")
    deltas = []
    for key in weights:
      delta = (after[key] - before[key]).abs().max().item()
      if not (0 <= delta < float("inf")):
        raise ValueError(f"Nonfinite difference for {model}.{key}")
      deltas.append(delta)
    changes[model] = {
      "changed_matrices": sum(delta > 0 for delta in deltas),
      "total_matrices": len(weights),
      "max_abs_change": max(deltas),
    }
    if not changes[model]["changed_matrices"]:
      raise RuntimeError(f"No trainable matrix changed in {model}")
  return changes


def load_initial_weights(runner, directory):
  """Warm-start the three networks, including their normalization buffers."""
  def read(name):
    return torch.load(directory / name, map_location="cpu", weights_only=True)

  actor = runner.policy_learner.actor
  critic = runner.policy_learner.critic
  actor.load_state_dict(read("actor.pt"), strict=True)
  critic.load_state_dict(read("critic.pt"), strict=True)
  runner._wm.load_bundle(read("world_model.pt"))
  for model in (actor, critic, runner._dynamics):
    if not all(torch.isfinite(p).all() for p in model.parameters()):
      raise ValueError(f"Nonfinite parameters in {type(model).__name__}")
  print(f"[warm start] Loaded actor, critic and world model from {directory}", flush=True)


@contextmanager
def isolated_rng(device):
  """Do not reseed exploration or replay sampling when checking a candidate."""
  py_state, np_state = random.getstate(), np.random.get_state()
  devices = [torch.device(device)] if device.startswith("cuda") else []
  try:
    with torch.random.fork_rng(devices=devices):
      yield
  finally:
    random.setstate(py_state)
    np.random.set_state(np_state)
