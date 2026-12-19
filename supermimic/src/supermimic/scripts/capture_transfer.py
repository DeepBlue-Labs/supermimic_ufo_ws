"""Extract pre-policy states, never the actions of the policy being optimized."""

import argparse
import json
from pathlib import Path

import numpy as np

from supermimic.transfer.sim import sha


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--deploy", type=Path, required=True)
  parser.add_argument("--trials", type=Path, required=True)
  parser.add_argument("--policy", help="部署工程 policies/ 下的策略目录名，默认从记录中识别")
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  policy = args.policy
  if policy is None:
    run = json.loads((args.trials / "interactive" / "run.json").read_text())
    paths = [Path(k) for k in run["artifact_sha256"]]
    options = [p.parent.name for p in paths if p.match("policies/*/policy_motion.onnx")]
    if len(options) != 1:
      parser.error("起步记录中找不到唯一的策略，请指定 --policy。")
    policy = options[0]
  if policy in ("", ".", "..") or Path(policy).name != policy:
    parser.error("--policy 应为 policies/ 下的目录名。")
  pol = args.deploy / "policies" / policy
  base = json.loads((pol / "server_export.json").read_text())
  cfg = json.loads((pol / "contract.json").read_text())
  assert (
    cfg["decimation"] == 10 and cfg["physics_dt"] == 0.002 and not cfg["sim2real_supported"]
  )
  for k, h in base["files"].items():
    assert sha(pol / k) == h
  ref = np.load(pol / "reference.npz", allow_pickle=False)
  assert len(ref["joint_pos"]) == 151 and list(ref["joint_names"]) == cfg["joint_names"]
  states = []
  captures = {}
  for mode in ("interactive", "nominal"):
    folder = args.trials / mode
    trace = np.load(folder / "trace.npz", allow_pickle=False)
    ix = np.flatnonzero(trace["phase"] == "POLICY")
    i = ix[0]
    assert (
      i > 0
      and trace["phase"][i - 1] == "PREPARE"
      and np.array_equal(trace["motion_frame"][ix], np.arange(151))
    )
    assert (
      json.loads((folder / "run.json").read_text())["artifact_sha256"][
        f"policies/{policy}/policy_motion.onnx"
      ]
      == base["files"]["policy_motion.onnx"]
    )
    # pose.csv / state.csv contain post-step state. Trace measurements are pre-step.
    pos = np.loadtxt(folder / "pose.csv", delimiter=",")[i - 1, 3:]
    velocity = np.loadtxt(folder / "state.csv", delimiter=",", skiprows=1)[i - 1, 2:5]
    qvel = np.r_[velocity, trace["observation"][i, 21:24], trace["measured_joint_vel"][i]]
    assert np.allclose(pos[7:], trace["measured_joint_pos"][i], atol=1e-7)
    assert np.allclose(pos[3:7], trace["measured_imu_quat_wxyz"][i], atol=1e-7)
    states.append(np.r_[pos, qvel, trace["target"][i - 1]])
    captures[mode] = dict(
      frame0_tick=int(i),
      root_xyz=pos[:3].tolist(),
      root_v=velocity.tolist(),
      trace_sha256=sha(folder / "trace.npz"),
    )
  states.append(
    np.r_[
      ref["root_pos_w"][0],
      ref["root_quat_w"][0],
      ref["joint_pos"][0],
      np.zeros(35),
      ref["joint_pos"][0],
    ]
  )
  assert np.max(abs(ref["joint_vel"][0])) == 0 and np.max(abs(ref["root_lin_vel_w"][0])) == 0
  data = dict(entries=np.array(states, dtype=np.float64))
  for field in (
    "joint_names",
    "root_quat_w",
    "root_pos_w",
    "root_lin_vel_w",
    "joint_pos",
    "joint_vel",
  ):
    data[field] = ref[field]
  for field in ("default_joint_pos", "action_scale", "kp", "kd", "effort_limits"):
    data[field] = np.array(cfg[field], np.float32)
  np.savez_compressed(args.out / "profile.npz", **data)
  xml = args.deploy / "assets/supermimic_g1"
  output = dict(
    actor_sha256=base["actor_sha256"],
    reference_sha256=base["files"]["reference.npz"],
    source_motion_sha256=base["source_reference_sha256"],
    captures=captures,
    profile_sha256=sha(args.out / "profile.npz"),
    scene_files={path.name: sha(path) for path in xml.glob("*.xml")},
  )
  (args.out / "profile.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
  main()
