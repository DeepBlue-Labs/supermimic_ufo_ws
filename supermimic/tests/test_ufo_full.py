from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from supermimic.ufo_full import UfoLaunch, UfoRecoveryController, write_motion_manifest


def _motion(path: Path) -> Path:
  np.savez(
    path,
    fps=np.asarray([50.0], dtype=np.float32),
    joint_names=np.asarray(["joint_a", "joint_b"]),
    joint_pos=np.zeros((4, 2), dtype=np.float32),
    root_pos_w=np.zeros((4, 3), dtype=np.float32),
    root_quat_w=np.tile(np.asarray([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (4, 1)),
  )
  return path


def test_manifest_uses_supermimic_motion_without_copy(tmp_path: Path):
  motion = _motion(tmp_path / "punch.npz")
  robot = tmp_path / "robot.yaml"
  robot.write_text("name: test\n")
  manifest = write_motion_manifest([motion], tmp_path / "manifest.yaml", robot_config=robot)
  data = json.loads(manifest.read_text())
  assert data["datasets"][0]["source_path"] == str(motion.resolve())
  assert data["datasets"][0]["format"] == "robot_state_npz"
  assert data["robot_config"] == str(robot.resolve())


@pytest.mark.parametrize("algorithm", ["fb", "tech"])
def test_launch_command_selects_complete_ufo_backend(tmp_path: Path, algorithm: str):
  launch = UfoLaunch(
    algorithm=algorithm,
    motion_files=(tmp_path / "motion.npz",),
    work_dir=tmp_path / "run",
    smoke=True,
  )
  command = launch.command(tmp_path / "manifest.yaml")
  assert command[1:3] == ["-m", "ufo.train"]
  assert command[command.index("--agent") + 1] == algorithm
  assert "--smoke" in command


class _FakeModel:
  def tracking_inference(self, reference):
    return reference + 2.0


class _FakeAgent:
  _model = _FakeModel()

  def act(self, observation, latent, mean):
    assert mean is True
    return observation + latent


def test_recovery_controller_is_closed_loop():
  controller = UfoRecoveryController(_FakeAgent(), "fb")
  action = controller.act(torch.tensor([[1.0]]), torch.tensor([[3.0]]))
  torch.testing.assert_close(action, torch.tensor([[6.0]]))
