"""G1 示例动作的固定场景部署微调与复测。"""

import argparse
import os
from pathlib import Path

from supermimic.pad_target import DEFAULT_PAD_KGF, positive_kgf

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "transfer"


def main():
  cli = argparse.ArgumentParser(prog="run.sh transfer", description=__doc__)
  cli.add_argument("--pad-kgf", type=float, default=DEFAULT_PAD_KGF, help="无推扰击靶的目标峰值，单位 kgf")
  cli.add_argument(
    "--check", action="store_true", help="只复测指定策略，默认比较两份随附策略"
  )
  cli.add_argument("--actor", type=Path, help="微调使用与起步数据匹配的策略，复测可指定其他 .pt")
  cli.add_argument("--profile", type=Path, default=DATA)
  cli.add_argument(
    "--runtime",
    type=Path,
    default=os.getenv("G1_RUNTIME") or DATA,
    help="默认使用随包的部署场景和 MuJoCo 3.3.6",
  )
  cli.add_argument("--output", type=Path, default=ROOT / "runs")

  # 计算设备、搜索轮数和验证间隔
  cli.add_argument("--device", default="cuda:0")
  cli.add_argument("--workers", type=int, default=4)
  cli.add_argument("--generations", type=int, default=80)
  cli.add_argument("--pairs", type=int, default=10)
  cli.add_argument("--rank", type=int, default=8)
  cli.add_argument("--sigma", type=float, default=0.018)
  cli.add_argument("--check-every", type=int, default=4)
  cli.add_argument("--seed", type=int, default=20261218)
  cli.add_argument("--concise", action="store_true", help="精简终端输出，保留完整日志")
  args = cli.parse_args()
  try:
    args.pad_kgf = positive_kgf(args.pad_kgf)
  except ValueError as exc:
    cli.error(str(exc))
  if (
    min(args.workers, args.generations, args.pairs, args.check_every, args.rank) < 1
    or args.rank > 32
    or not 0 < args.sigma <= 0.06
  ):
    cli.error("Invalid search or batch configuration")
  if not args.check and args.actor is None:
    args.actor = Path(os.getenv("G1_ACTOR") or DATA / "actor_009000.pt")
  if args.actor and not args.actor.is_file():
    cli.error(f"找不到策略文件 {args.actor}")
  from supermimic.runners.transfer_runner import train

  train(args)


if __name__ == "__main__":
  main()
