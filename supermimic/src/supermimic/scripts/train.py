"""Train SuperMimic by task ID or run the G1 punch workflow."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
from contextlib import chdir
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import mjlab.tasks  # noqa: F401
import numpy as np
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.registry import list_tasks, load_env_cfg

from supermimic.pad_target import DEFAULT_PAD_KGF, positive_kgf
from supermimic.runners.exporter import export_motion, verify_motion_export
from supermimic.runners.supermimic_runner import (
  SuperMimicRunner,
  SuperMimicRunnerCfg,
  build_actor,
  build_world_model,
)
from supermimic.scripts.evaluate import evaluate, train_with_pad_checks
from supermimic.scripts.train_utils import (
  create_env,
  download_registry_motions,
  load_initial_weights,
  setup_device,
  verify_updates,
)
from supermimic.tasks import ROBUST_TASK_ID
from supermimic.tasks.punch_pad import CHUQUAN_SHA256, PadObjective, configure_pad, select_pad
from supermimic.tasks.ufo_robust import PushPlan, configure_motion, motion_plan

ROOT = Path(__file__).resolve().parents[4]
PUNCH = ROOT / "motions" / "chuquan_1209.npz"
PUNCH_MODES = ("preview", "smoke", "train", "evaluate")


@dataclass
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  runner: SuperMimicRunnerCfg

  # Experiment & Environment
  num_envs: int = 4096
  device: str | None = None
  registry_name: str | None = None
  motion_file: str | None = None

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id, play=False)
    runner_cfg = SuperMimicRunnerCfg()
    if task_id == ROBUST_TASK_ID:
      runner_cfg.actor_obs = "proprio"
      runner_cfg.history_length = 4
    return TrainConfig(
      env=env_cfg,
      runner=runner_cfg,
    )

  def make_runner(self, task_id: str, device: str) -> SuperMimicRunner:
    """Both entry points share the same simulator and runner setup."""
    env = create_env(self.env, self.num_envs, device)
    try:
      return SuperMimicRunner(
        env=env,
        cfg=self.runner,
        task_id=task_id,
        registry_name=self.registry_name,
        device=device,
      )
    except Exception:
      env.close()
      raise


def train_task() -> None:
  # Parse first argument to choose the task.
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    config=mjlab.TYRO_FLAGS,
  )

  device = setup_device(args.device)
  print(f"[INFO] Loading environment: {chosen_task}")

  if not args.motion_file and not args.registry_name:
    args.motion_file = str(PUNCH)
  if args.motion_file:
    # Local motions handed straight to MotionLoader (globs/concatenates).
    if "," in args.motion_file:
      args.env.commands["motion"].motion_file = [
        os.path.expanduser(p.strip()) for p in args.motion_file.split(",")
      ]
    else:
      args.env.commands["motion"].motion_file = os.path.expanduser(args.motion_file)
    args.registry_name = None  # avoid linking a stale registry artifact for lineage
    print(f"[INFO] Using local motion file: {args.motion_file}")
  else:
    motion_file = download_registry_motions(args.registry_name)
    if motion_file is not None:
      args.env.commands["motion"].motion_file = motion_file

  # Auto-detect representation from task_id if not explicitly set
  if "MaxCoord" in chosen_task and args.runner.representation == "gencoord":
    args.runner.representation = "maxcoord"
    print("[INFO] Auto-detected maxcoord representation from task_id")

  args.env.commands["motion"].sampling_mode = (
    "external" if args.runner.sampling_mode == "return" else args.runner.sampling_mode
  )

  args.make_runner(chosen_task, device).run()


def build_runner(args, plan: PushPlan, job: Path) -> SuperMimicRunner:
  device = setup_device(args.device)
  cfg = TrainConfig.from_task(ROBUST_TASK_ID)
  cfg.num_envs = args.num_envs
  cfg.env.seed = args.seed
  configure_motion(cfg.env, args.motion, plan)
  auto = getattr(args, "auto_pad", False)
  if auto and args.pad is not None:
    from supermimic.tasks.auto_pad import configure_auto_pad
    configure_auto_pad(cfg.env, args.pad, training=args.mode == "train")
  elif args.pad is not None:
    configure_pad(cfg.env, args.pad, learn_contact=args.pad_objective)
  if args.pad_objective or auto:
    cfg.env.sim.mujoco.timestep = 0.002
    cfg.env.decimation = 10
    cfg.env.sim.mujoco.iterations = 20
    cfg.env.sim.mujoco.ls_iterations = 50
  rc = cfg.runner
  rc.sampling_mode = "start"
  rc.max_iterations = args.iterations
  rc.run_name = job.name
  rc.export_checkpoints = rc.log_checkpoint_artifacts = False
  rc.save_interval = args.save_every or args.iterations
  if args.compact:
    # For CPU validation: same learners, four-frame history and recovery events.
    rc.actor_hidden_dims = (128, 128, 64)
    rc.dynamics_hidden_dims = (128, 128, 128)
    rc.critic_hidden_dims = (64, 32)
    rc.policy.horizon = 12
    rc.wm.num_batches = 2
    rc.replay_ratio = 4
  if args.mode == "train":
    # Keep the chosen network shapes. Bound batch memory on smaller GPUs.
    rc.policy.batch_size = min(rc.policy.batch_size, args.num_envs)
    rc.wm.batch_size = min(rc.wm.batch_size, args.num_envs)
    if args.num_envs < 512:
      rc.buffer_size = 256
      if not auto:  # Automatic calibration, training and testing share the same solver.
        cfg.env.sim.mujoco.iterations = max(40, cfg.env.sim.mujoco.iterations)
        cfg.env.sim.mujoco.ls_iterations = max(80, cfg.env.sim.mujoco.ls_iterations)
  if args.pad_objective and args.mode == "train":
    rc.buffer_size = 512
    # Leave space for the 2 ms validation environment and CUDA graph capture.
    rc.policy.batch_size = min(2048, args.num_envs)
    if args.init_dir:
      rc.policy.lr = 4e-5
      rc.policy.noise = 0.04
      rc.wm.lr = 1e-4
  if args.mode == "smoke":
    rc.log_interval = 1
    rc.wm.num_batches = 1
    rc.policy.batch_size = rc.wm.batch_size = args.num_envs
    rc.policy.horizon = 4
    rc.replay_ratio = rc.wm.horizon
    rc.buffer_size = 32
    rc.actor_hidden_dims = rc.dynamics_hidden_dims = (64, 64)
    rc.critic_hidden_dims = (64, 32)
  elif args.mode == "evaluate":
    rc.buffer_size = 32
    rc.policy.batch_size = args.num_envs
    rc.policy.noise = 0.0
    cfg.env.events.pop("ufo_initial_state_noise_curriculum")
    cmd = cfg.env.commands["motion"]
    cmd.pose_range, cmd.velocity_range = {}, {}
    cmd.joint_position_range = (0.0, 0.0)

  runner = cfg.make_runner(ROBUST_TASK_ID, device)
  try:
    if abs(runner.env.unwrapped.step_dt - 0.02) > 1e-7:
      raise ValueError("Expected a 50 Hz control rate")
    if auto and args.pad_objective:
      from supermimic.tasks.auto_pad import AutoPadObjective
      runner._representation.pad_objective = AutoPadObjective(
        args.pad, args.reference, runner.motion_cmd.cfg.body_names, device
      )
    elif args.pad_objective:
      wrist = runner.motion_cmd.cfg.body_names.index("right_wrist_yaw_link")
      runner._representation.pad_objective = PadObjective(args.pad, wrist)
    if args.mode != "evaluate":
      runner.replay_buffer.enable_recovery_sampling(
        args.recovery_fraction, steps=25 if args.pad_objective else 12
      )
    return runner
  except Exception:
    runner.env.close()
    raise


def parse_punch_args() -> argparse.Namespace:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("mode", choices=PUNCH_MODES)
  ap.add_argument("--motion", type=Path, default=PUNCH, help="默认使用随包出拳动作")
  ap.add_argument("--save-every", type=int, default=0, help="额外保存检查点的间隔，0 仅保留首轮和末轮")
  ap.add_argument("--output", type=Path, default=Path("runs"))
  ap.add_argument("--iterations", type=int, default=20000)
  ap.add_argument("--compact", action="store_true", help="使用紧凑网络做 CPU 训练或对应评测")
  ap.add_argument("--num-envs", type=int)
  ap.add_argument("--seed", type=int)
  ap.add_argument("--device", help="如 cuda:0 或 cpu，短测自动选择设备")
  ap.add_argument("--recovery-fraction", type=float, default=0.25)
  ap.add_argument("--checkpoint", type=Path)
  ap.add_argument("--init-dir", type=Path, help="Warm-start all networks from a checkpoint directory")
  ap.add_argument("--pad-objective", action="store_true", help="为固定靶启用定力训练和 2 ms 物理步长。自动靶已启用。")
  ap.add_argument(
    "--pad-kgf",
    type=float,
    help=f"目标峰值，单位 kgf，须为正数。自动靶默认 {DEFAULT_PAD_KGF:g}，评测沿用训练标定。不加 --auto-pad 时启用固定靶。",
  )
  ap.add_argument(
    "--pad-x",
    type=float,
    help="Override virtual face X in metres from the environment origin",
  )
  ap.add_argument(
    "--speed", type=float, default=0.30, help="Evaluation speed delta, m/s"
  )
  ap.add_argument("--auto-pad", action="store_true", help="第二阶段自动放靶，保留第一阶段拳路")
  ap.add_argument("--teacher-onnx", type=Path, help="仅用于预览第一阶段 ONNX 的空挥")
  ap.add_argument("--pad-reference", type=Path, help="评测时指定已保存的 pad_reference.npz")
  args = ap.parse_args()
  if (args.teacher_onnx or args.pad_reference) and not args.auto_pad:
    ap.error("--teacher-onnx 和 --pad-reference 仅用于 --auto-pad。")
  if args.pad_kgf is not None:
    try:
      args.pad_kgf = positive_kgf(args.pad_kgf)
    except ValueError as exc:
      ap.error(str(exc))
  if args.auto_pad:
    if args.mode == "smoke" or args.pad_x is not None:
      ap.error("自动靶仅用于 preview、train、evaluate，靶位由程序标定。")
    if args.mode == "train" and not args.init_dir:
      ap.error("第二阶段 --auto-pad 必须用 --init-dir 指定第一阶段三网权重目录。")
    if args.teacher_onnx:
      if args.mode != "preview" or args.init_dir or not args.teacher_onnx.is_file():
        ap.error("--teacher-onnx 仅用于预览已有 ONNX，不能与 --init-dir 混用。")
      args.teacher_onnx = args.teacher_onnx.resolve()
    if args.pad_reference:
      if args.mode != "evaluate" or not args.pad_reference.is_file():
        ap.error("--pad-reference 仅用于评测，请指定保存的标定文件。")
      args.pad_reference = args.pad_reference.resolve()
    if args.pad_kgf is None and args.mode != "evaluate":
      args.pad_kgf = DEFAULT_PAD_KGF
    args.pad_objective = True
  if args.compact and args.mode == "smoke":
    ap.error("smoke 已使用专用小网络，--compact 用于 train 或 evaluate。")
  if args.device is None:
    args.device = "cpu" if args.mode == "smoke" and not torch.cuda.is_available() else "cuda:0"
  if args.mode == "train" and args.device == "cpu" and not args.compact:
    print("提示：完整网络在 CPU 上很慢，快速验证可添加 --compact。", flush=True)
  if args.save_every < 0 or args.iterations < 2:
    ap.error("--save-every 不能小于 0，--iterations 不能小于 2")
  if args.num_envs is None:
    args.num_envs = {"smoke": 8, "evaluate": 32}.get(args.mode, 128)
  if args.seed is None:
    args.seed = 20261215 if args.mode == "evaluate" else 20261123
  if args.num_envs < 1 or not 0 <= args.recovery_fraction <= 1:
    ap.error("Invalid environment count or recovery fraction")
  if args.mode == "evaluate":
    if (
      not args.checkpoint
      or not args.checkpoint.is_file()
      or not 0 < args.speed < np.inf
    ):
      ap.error("Evaluation needs an actor checkpoint and positive finite speed")
    args.checkpoint = args.checkpoint.resolve()
  elif args.checkpoint is not None:
    ap.error("Use --checkpoint for evaluation or --init-dir for training.")
  if args.init_dir:
    args.init_dir = args.init_dir.resolve()
    calibration = args.auto_pad and args.mode == "preview"
    if not calibration and (args.mode != "train" or not args.pad_objective):
      ap.error("--init-dir 用于第二阶段训练或 --auto-pad 空挥预览。")
    for name in ("actor.pt", "critic.pt", "world_model.pt"):
      if not (args.init_dir / name).is_file():
        ap.error(f"Missing warm start file {name}")
  if args.pad_objective and not args.auto_pad and (args.pad_kgf is None or args.pad_x is not None):
    ap.error("固定靶定力训练需设置 --pad-kgf，并使用标定靶位。")
  args.motion = args.motion.resolve()
  if not args.motion.is_file():
    ap.error(f"未找到动作文件 {args.motion}")
  args.motion_sha = hashlib.sha256(args.motion.read_bytes()).hexdigest()
  if args.motion == PUNCH and args.motion_sha != CHUQUAN_SHA256:
    ap.error("随包出拳文件校验失败，请重新解压原始文件。")
  if args.mode == "smoke":
    args.iterations = 16
  try:
    args.pad = None if args.auto_pad else select_pad(args.pad_kgf, args.motion_sha)
    if args.pad_x is not None:
      if args.pad is None:
        ap.error("--pad-x requires --pad-kgf")
      args.pad = replace(args.pad, face_xyz=(args.pad_x, *args.pad.face_xyz[1:]))
  except ValueError as error:
    ap.error(str(error))
  return args


def run_punch(args: argparse.Namespace) -> None:
  plan = motion_plan(args.motion, args.iterations)
  if args.mode == "smoke":
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    plan = replace(plan, probe=(8, 0.12, 0.0))
  if args.mode == "evaluate":
    plan = replace(plan, probe=(8, 0.0, 0.0))
  if args.mode == "train" and args.iterations <= plan.frames + plan.warmup:
    raise SystemExit("完整训练需要足够的轮次以触发扰动，建议至少 300 轮。快速检查请用 smoke。")
  metadata = {
    "mode": args.mode,
    "task": ROBUST_TASK_ID,
    "motion": str(args.motion),
    "motion_sha256": args.motion_sha,
    "network": "smoke" if args.mode == "smoke" else ("compact" if args.compact else "full"),
    "save_every": args.save_every,
    "control_hz": 50,
    "torch": str(torch.__version__),
    "seed": args.seed,
    "num_envs": args.num_envs,
    "device": args.device,
    "iterations": args.iterations,
    "plan": asdict(plan),
    "last_step": plan.last,
    "recovery_fraction": args.recovery_fraction,
  }
  if args.pad is not None:
    metadata.update(pad=asdict(args.pad), target_n=args.pad.target_n)
  if args.pad_objective:
    metadata.update(
      pad_objective=True, physics_dt=0.002, decimation=10, recovery_steps=25,
      init_dir=str(args.init_dir) if args.init_dir else None,
    )
  if args.auto_pad and args.mode == "preview" and not (args.init_dir or args.teacher_onnx):
    from supermimic.tasks.pad_plan import detect_strikes
    nominal = detect_strikes(args.motion, args.pad_kgf)
    print(json.dumps({**nominal.target_info(), "npz_only": [s.report() for s in nominal.strikes]}, indent=2))
    print("仅为 NPZ 几何估计，正式放靶需校准第一阶段空挥。")
    return
  print(json.dumps(metadata, indent=2, ensure_ascii=False), flush=True)
  if args.mode == "preview" and not args.auto_pad:
    print(f"动作校验通过  {plan.frames} 帧，29 个关节，50 Hz。")
    return
  if args.device.startswith("cuda") and not torch.cuda.is_available():
    raise RuntimeError("未检测到 CUDA。检查驱动，或执行 ./run.sh smoke --device cpu。")
  args.output.mkdir(parents=True, exist_ok=True)
  job = Path(
    tempfile.mkdtemp(
      prefix=f"{args.motion.stem}-{args.mode}-", dir=args.output.resolve()
    )
  )
  print(f"Run directory: {job}", flush=True)
  os.environ["WANDB_MODE"] = "disabled"
  random.seed(args.seed)
  np.random.seed(args.seed)
  torch.manual_seed(args.seed)
  with chdir(job):
    if args.auto_pad:
      from supermimic.scripts.pad_stage import prepare_stage
      info = prepare_stage(args, plan, job, build_runner)
      metadata.update(auto_pad=info, pad=asdict(args.pad), **args.pad.target_info())
      if args.mode == "preview":
        Path("run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"空挥标定已保存 {job / 'pad_reference.npz'}")
        return
    runner = build_runner(args, plan, job)
    cfg = runner.cfg
    metadata["training"] = dict(
      actor_hidden_dims=cfg.actor_hidden_dims, critic_hidden_dims=cfg.critic_hidden_dims,
      dynamics_hidden_dims=cfg.dynamics_hidden_dims, history_length=cfg.history_length,
      policy_batch=cfg.policy.batch_size, wm_batch=cfg.wm.batch_size,
      wm_batches=cfg.wm.num_batches, buffer_size=cfg.buffer_size,
      solver_iterations=runner.env.unwrapped.cfg.sim.mujoco.iterations,
      ls_iterations=runner.env.unwrapped.cfg.sim.mujoco.ls_iterations,
    )
    Path("run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if args.mode == "evaluate":
      try:
        if args.auto_pad:
          from supermimic.scripts.pad_stage import evaluate_auto
          result = evaluate_auto(runner, plan, args)
        else:
          result = evaluate(runner, plan, args)
      finally:
        runner.env.close()
    else:
      event = runner.env.unwrapped.event_manager.get_term_cfg("push_robot").func
      hand = runner.action_manager.get_term("joint_pos")
      if args.init_dir:
        load_initial_weights(runner, args.init_dir)
      candidates = {}
      if args.mode == "train" and args.pad_objective:
        candidates = train_with_pad_checks(runner, args, plan, job, build_runner)
      else:
        runner.run()
      (log_dir,) = (job / "logs" / ROBUST_TASK_ID).iterdir()
      result = {"actor": str(log_dir / "actor.pt"), **event.stats(), **candidates}
      if args.pad is not None:
        result["pad"] = hand.meter.stats()
        if args.auto_pad:
          # Generic meter aggregates all episodes, even free and pushed trials.
          result.update(args.pad.target_info())
          result["pad"].pop("in_band")
          result["pad"]["scope"] = "all_training_episodes_diagnostic_only"
        if not result["pad"]["contacts"] and args.mode == "train":
          result["warning"] = (
            "No completed training episode touched the pad. Check reach in the free evaluation."
          )
          print(result["warning"])
      # A small environment count can leave an entire short run without a
      # learner update, even when physical disturbances have been recorded.
      checkpoints = log_dir / "checkpoints"
      result["updates"] = verify_updates(
        checkpoints / "ckpt_000001", checkpoints / f"ckpt_{args.iterations:06d}"
      )
      print(f"实际扰动 {result['pushes']} 次，三个网络的权重更新均已验证。")
      print(f"策略文件 {result['actor']}")
      if not result["pushes"]:
        raise RuntimeError("No disturbances reached the robot during this run")
    Path("result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.auto_pad and args.mode == "train":
      if result["best_actor"]:
        print(f"通过拳路和力度筛选的策略 {result['best_actor']}")
      else:
        print("尚无策略同时通过拳路、稳定性和逐拳力度筛选，保留末轮用于排查。")
    print(f"Results: {job / 'result.json'}")


def export_punch() -> None:
  """Rebuild just the G1 actor and motion context from a local training run."""
  ap = argparse.ArgumentParser(prog="run.sh export", description="将出拳策略导出为 ONNX")
  source = ap.add_mutually_exclusive_group(required=True)
  source.add_argument("--latest", action="store_true", help="使用最近完成的训练")
  source.add_argument("--checkpoint", type=Path, help="训练生成的 actor.pt 或 actor_编号.pt")
  ap.add_argument("--output", type=Path, default=Path("runs"), help="训练结果根目录，带编号的策略也导出到此处")
  ap.add_argument("--motion", type=Path, default=PUNCH, help="与训练一致的动作文件")
  args = ap.parse_args(sys.argv[2:])
  motion = args.motion.resolve()
  if not motion.is_file():
    ap.error(f"找不到动作文件 {motion}")
  if args.latest:
    results = args.output.resolve().glob(f"{motion.stem}-train-*/result.json")
    last = max(results, key=lambda p: p.stat().st_mtime_ns, default=None)
    if last is None:
      ap.error(f"在 {args.output} 下未找到已完成的 {motion.stem} 训练。")
    job = last.parent
    # Resolve paths relative to the job so the whole run can be moved.
    if json.loads((job / "run.json").read_text()).get("auto_pad"):
      directory = job / "pad_candidates"
      best = json.loads((directory / "manifest.json").read_text())["best"]
      if not best:
        ap.error("最近的自动靶训练没有通过筛选的策略，未自动导出。")
      checkpoint = directory / best
    else:
      weights = list((job / "logs" / ROBUST_TASK_ID).glob("*/actor.pt"))
      if len(weights) != 1:
        ap.error(f"无法确定末轮策略，请用 --checkpoint 指定 {job} 内的 actor.pt。")
      checkpoint = weights[0]
  else:
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
      ap.error(f"找不到策略文件 {checkpoint}")
    job = next((p for p in checkpoint.parents if (p / "run.json").is_file()), None)

  cfg = TrainConfig.from_task(ROBUST_TASK_ID)
  candidate = checkpoint.parent.name == "pad_candidates" and checkpoint.match("actor_*.pt")
  if checkpoint.name == "actor.pt" or (candidate and job is not None):
    if job is None:
      ap.error("找不到 run.json，请保留训练目录结构。")
    run = json.loads((job / "run.json").read_text())
    if run["mode"] != "train" or run["task"] != ROBUST_TASK_ID:
      ap.error("请使用 G1 抗扰出拳训练生成的检查点。")
    net = run["training"]
    cfg.runner.actor_hidden_dims = tuple(net["actor_hidden_dims"])
    cfg.runner.dynamics_hidden_dims = tuple(net["dynamics_hidden_dims"])
    cfg.runner.history_length = net["history_length"]
    cfg.env.seed = run["seed"]
    iterations, motion_hash = run["iterations"], run["motion_sha256"]
    run_name = job.name
    policy = checkpoint.with_suffix(".onnx") if candidate else checkpoint.with_name("policy_motion.onnx")
  elif checkpoint.match("actor_*.pt") and checkpoint.stem[6:].isdigit():
    # Standalone deployment examples share the full G1 network and motion.
    iterations, motion_hash = 10_000, CHUQUAN_SHA256
    run_name, policy = checkpoint.stem, args.output.resolve() / f"{checkpoint.stem}.onnx"
  else:
    ap.error("请选择 actor.pt 或带编号的 actor_*.pt 策略。")
  if hashlib.sha256(motion.read_bytes()).hexdigest() != motion_hash:
    ap.error("动作与训练记录不匹配，请用 --motion 指定训练时的动作文件。")
  print(f"正在加载出拳策略  {checkpoint}", flush=True)
  configure_motion(cfg.env, motion, motion_plan(motion, iterations))
  device = setup_device("cpu")
  env = create_env(cfg.env, 1, device)
  try:
    wm = build_world_model(cfg.runner, env, device)
    actor = build_actor(cfg.runner, wm, device).eval()
    actor.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    widths = wm.representation.proprio_term_widths(wm.num_actions)
    policy.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=policy.parent) as tmp:
      export_motion(actor, env.unwrapped, tmp, run_name, policy.name, widths)
      candidate = Path(tmp) / policy.name
      error = verify_motion_export(actor, str(candidate))
      candidate.replace(policy)
  finally:
    env.close()
  print(f"训练权重  {checkpoint}")
  print(f"ONNX 校验通过  {wm.num_actions} 维动作，最大绝对误差 {error:.2e}")
  print(f"导出策略  {policy}  ({policy.stat().st_size / 2**20:.1f} MiB)")


def main() -> None:
  if sys.argv[1:2] == ["export"]:
    export_punch()
  elif len(sys.argv) > 1 and sys.argv[1] in PUNCH_MODES:
    args = parse_punch_args()
    try:
      run_punch(args)
    except ValueError as exc:
      if not args.auto_pad:
        raise
      raise SystemExit(f"自动靶未通过检查  {exc}") from exc
  else:
    train_task()


if __name__ == "__main__":
  main()
