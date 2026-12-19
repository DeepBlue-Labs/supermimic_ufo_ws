"""Launch RoboParty UFO training or use a trained FB-CPR-Aux or TeCH agent."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import torch

UfoAlgorithm = Literal["fb", "tech"]


def _safe_name(value: str) -> str:
  cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.-")
  return cleaned or "motion"


def package_root() -> Path:
  """Return the source root containing the vendored ``ufo`` and configs."""
  return Path(__file__).resolve().parents[1]


def default_robot_config() -> Path:
  return package_root() / "configs" / "robots" / "g1_29dof.yaml"


def write_motion_manifest(
  motion_files: Sequence[str | Path],
  output_path: str | Path,
  *,
  robot_config: str | Path | None = None,
) -> Path:
  """Write a UFO manifest that consumes SuperMimic NPZ files without copying."""
  files = [Path(path).expanduser().resolve() for path in motion_files]
  if not files:
    raise ValueError("At least one motion file is required")
  missing = [str(path) for path in files if not path.is_file()]
  if missing:
    raise FileNotFoundError(f"Motion files do not exist: {missing}")

  robot = Path(robot_config).expanduser().resolve() if robot_config else default_robot_config().resolve()
  if not robot.is_file():
    raise FileNotFoundError(f"UFO robot config does not exist: {robot}")

  weight = 1.0 / len(files)
  datasets = []
  used_names: set[str] = set()
  for index, path in enumerate(files):
    name = _safe_name(path.stem)
    if name in used_names:
      name = f"{name}_{index}"
    used_names.add(name)
    datasets.append(
      {
        "name": name,
        "format": "robot_state_npz",
        "source_path": str(path),
        "weight": weight,
        "auto_build": {
          "train_clip_seconds": 10.0,
          "clip_stride_seconds": 10.0,
          "keep_short": True,
          "min_clip_seconds": 0.1,
        },
      }
    )

  output = Path(output_path).expanduser().resolve()
  output.parent.mkdir(parents=True, exist_ok=True)
  # JSON is valid YAML and avoids a second configuration writer dependency.
  output.write_text(
    json.dumps({"robot_config": str(robot), "datasets": datasets}, ensure_ascii=False, indent=2) + "\n"
  )
  return output


@dataclass(frozen=True)
class UfoLaunch:
  algorithm: UfoAlgorithm
  motion_files: tuple[Path, ...]
  work_dir: Path
  num_envs: int = 16
  num_env_steps: int | None = None
  smoke: bool = False
  robot_config: Path | None = None
  extra_args: tuple[str, ...] = ()

  def command(self, manifest: Path) -> list[str]:
    if self.algorithm not in ("fb", "tech"):
      raise ValueError(f"Unsupported UFO algorithm: {self.algorithm}")
    if self.num_envs <= 0:
      raise ValueError("num_envs must be positive")
    command = [
      sys.executable,
      "-m",
      "ufo.train",
      "--agent",
      self.algorithm,
      "--data-manifest",
      str(manifest),
      "--work-dir",
      str(self.work_dir.resolve()),
      "--num-envs",
      str(self.num_envs),
      "--gpu-ids",
      "single",
    ]
    if self.num_env_steps is not None:
      command += ["--num-env-steps", str(self.num_env_steps)]
    if self.smoke:
      command.append("--smoke")
    command += list(self.extra_args)
    return command

  def run(self) -> subprocess.CompletedProcess[str]:
    self.work_dir.mkdir(parents=True, exist_ok=True)
    manifest = write_motion_manifest(
      self.motion_files,
      self.work_dir / "motion_manifest.yaml",
      robot_config=self.robot_config,
    )
    command = self.command(manifest)
    (self.work_dir / "launch_command.json").write_text(
      json.dumps(command, ensure_ascii=False, indent=2) + "\n"
    )
    return subprocess.run(command, check=True, text=True)


@dataclass
class UfoRecoveryController:
  """Map current and reference observations to a feedback recovery action."""

  agent: Any
  algorithm: UfoAlgorithm

  @classmethod
  def load(
    cls,
    checkpoint: str | Path,
    *,
    algorithm: UfoAlgorithm,
    device: str = "cuda",
  ) -> "UfoRecoveryController":
    if algorithm == "fb":
      from ufo.agents.fb_cpr_aux.agent import FBcprAuxAgent

      agent = FBcprAuxAgent.load(str(checkpoint), device=device)
    elif algorithm == "tech":
      from ufo.agents.tech.agent import TeCHAgent

      agent = TeCHAgent.load(str(checkpoint), device=device)
    else:
      raise ValueError(f"Unsupported UFO algorithm: {algorithm}")
    return cls(agent=agent, algorithm=algorithm)

  @torch.inference_mode()
  def act(
    self,
    observation: torch.Tensor | dict[str, torch.Tensor],
    reference_observation: torch.Tensor | dict[str, torch.Tensor],
  ) -> torch.Tensor:
    """Return a deterministic recovery action from the latest feedback state."""
    latent = self.agent._model.tracking_inference(reference_observation)
    return self.agent.act(observation, latent, mean=True)


def parse_args(argv: Sequence[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
  parser = argparse.ArgumentParser(
    description="Run complete UFO FB-CPR-Aux or TeCH training on SuperMimic motion NPZ files."
  )
  parser.add_argument("algorithm", choices=("fb", "tech"))
  parser.add_argument("--motion-file", action="append", required=True)
  parser.add_argument("--work-dir", type=Path, required=True)
  parser.add_argument("--num-envs", type=int, default=16)
  parser.add_argument("--num-env-steps", type=int)
  parser.add_argument("--robot-config", type=Path)
  parser.add_argument("--smoke", action="store_true")
  return parser.parse_known_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
  args, extra = parse_args(argv)
  launch = UfoLaunch(
    algorithm=args.algorithm,
    motion_files=tuple(Path(path) for path in args.motion_file),
    work_dir=args.work_dir,
    num_envs=args.num_envs,
    num_env_steps=args.num_env_steps,
    smoke=args.smoke,
    robot_config=args.robot_config,
    extra_args=tuple(extra),
  )
  launch.run()


if __name__ == "__main__":
  main()
