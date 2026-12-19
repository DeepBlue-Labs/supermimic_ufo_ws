# SuperMimic + UFO · G1 出拳训练

工程使用 SuperMimic 学习全身动作，结合 UFO 的物理参数随机化和推扰训练。策略读取 4 帧本体观测和参考动作目标，输出 29 维关节动作。

[环境配置](#环境配置)　[准备动作](#准备动作)　[第一阶段](#第一阶段抗扰训练)　[选择检查点](#选择检查点)　[第二阶段](#第二阶段软拳靶训练)　[击靶评测](#击靶评测)　[导出策略](#导出策略)　[代码导览](#代码导览)

工程包含 G1 模型、网格和[示例动作 NPZ](motions/chuquan_1209.npz)。从零训练无需已有策略或实机。两个阶段分别启动，使用同一份 NPZ。

| 阶段 | 需要准备 | 完成后检查 |
| --- | --- | --- |
| 第一阶段 · 无靶抗扰 | 一段 G1 动作 | 空挥能否做完，受推后能否及时站稳 |
| 第二阶段 · 软靶击打 | 同一动作、第一阶段的三个网络、目标力度 | 拳路能否保持，每拳能否按时达到目标力度，受推后能否做完 |

只练抗扰时，完成第一阶段即可[导出策略](#导出策略)。训练击靶时，**力度由 `--pad-kgf` 指定，单位为公斤力（kgf）**。下文用 3 kgf 举例，换目标只需修改 `PAD_KGF`。

## 环境配置

| 项目 | 准备内容 |
| --- | --- |
| 系统 | Linux x86_64 和 Bash。建议使用 Ubuntu 22.04 或同等环境。若希望直接安装预编译包，建议使用 glibc 2.34 或更新版本 |
| 显卡和图形库 | 支持 CUDA 12.8 的 NVIDIA 驱动、EGL 和 OpenGL。精简版 Ubuntu 缺少图形库时，可用 `sudo apt install libegl1 libgl1 libglfw3` 补齐 |
| 安装工具 | 准备 uv 或带 pip 的 Python 3。安装脚本会查找或下载 Python 3.11 |
| 网络和磁盘 | 需要访问 PyPI、PyTorch 和 GitHub。自动下载 Python 时还需要访问 `releases.astral.sh`。建议为依赖、缓存和训练结果预留至少 25 GB |

### 首次安装

如使用分享包，在下载目录运行 `tar -xzf supermimic_ufo_ws.tar.gz`。复制工程时保留目录结构和相对链接。已在含 [run.sh](run.sh) 的工程根目录时跳过第一行。

```bash
cd supermimic_ufo_ws
nvidia-smi
df -h . /tmp
chmod +x run.sh
unset PYTHON_BIN
./run.sh setup
```

`setup` 按 [uv.lock](supermimic/uv.lock) 创建 `supermimic/.venv`，使用 Python 3.11、PyTorch 2.11.0+cu128、MuJoCo 和 MuJoCo Warp 3.16.0。脚本自动使用项目环境，无需手动激活。

### 确认 GPU 能运行

```bash
./supermimic/.venv/bin/python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
print(torch.zeros(1, device="cuda:0"))
PY
```

应显示显卡型号和 CUDA 张量。若 `nvidia-smi` 正常但张量创建失败，请先检查驱动、设备访问权限和动态库环境。后面还要运行 `smoke`，验证仿真、推扰和网络更新。

<details>
<summary>安装和启动常见问题</summary>

- 想先查看安装计划，可执行 `./run.sh setup --dry-run`。首次运行仍可能下载 uv 和 Python。已有 Python 3.11 时可用 `UV_PYTHON="$(command -v python3.11)" ./run.sh setup` 指定解释器。
- 网络下载中断时，确认上述下载源可访问后重新执行 `./run.sh setup`。可通过 `UV_CACHE_DIR` 把依赖缓存放到空间充足的磁盘。训练参数 `--output` 只改变实验输出位置。
- 已有完整依赖环境时，可用 `export PYTHON_BIN="$(command -v python)"` 指定解释器。使用项目环境前执行 `unset PYTHON_BIN`。若系统中的 ROS 或其他环境加载了冲突的动态库，先在干净终端重试。
- 没有 GPU 时，可先做 NPZ 预览和 `./run.sh smoke --device cpu`。CPU 自检只验证 CPU 路径。

</details>

## 准备动作

每次打开新终端，先进入工程根目录，再执行以下几行。自定义动作时将 `MOTION` 改为自己的文件路径，保留随包文件。下文所有命令均使用同一个 Bash 终端。

```bash
G1=./run.sh
MOTION="$PWD/motions/chuquan_1209.npz"
OUT="$PWD/runs/$(basename "$MOTION" .npz)"
PAD_KGF=3.0
```

`PAD_KGF` 只影响拳靶相关命令。自动靶预览和训练省略 `--pad-kgf` 时默认使用 3 kgf。例如要练 2.5 kgf，把最后一行写成 `PAD_KGF=2.5`。同一动作更换力度时，可复用第一阶段检查点，从[第二阶段](#第二阶段软拳靶训练)重新标定和训练。

<details>
<summary>自定义 NPZ 的数据格式</summary>

每个文件只放一段动作，采样率为 50 Hz，至少 35 帧。下表中 T 为帧数，所有数值须有限。

| 字段 | 内容 |
| --- | --- |
| `fps`、`joint_names` | 帧率和 G1 的 29 个关节名。名称与顺序须和模型一致，可参照随包 NPZ |
| `joint_pos`、`joint_vel` | 关节位置和速度，均为 (T, 29) |
| `root_pos_w`、`root_quat_w` | 根节点世界位置 (T, 3) 和姿态 (T, 4)，单位四元数顺序为 `wxyz` |
| `root_lin_vel_w`、`root_ang_vel_w` | 世界坐标系下的根节点线速度和角速度，均为 (T, 3) |

</details>

### 检查动作和训练环境

```bash
"$G1" preview --motion "$MOTION"
"$G1" smoke --motion "$MOTION" --device cuda:0 --num-envs 4 --output "$OUT/smoke"
```

`preview` 校验动作格式并显示推扰计划。随包动作应显示 151 帧、29 个关节、50 Hz。`peak` 是推扰计划参考的关节速度峰值帧。拳端接触时间由第二阶段另行计算。

`smoke` 用小网络运行 16 轮。首次运行会编译仿真内核。看到实际推扰次数大于 0、三个网络都已更新，说明训练流程可以启动。自检权重只用于排查环境。

## 第一阶段抗扰训练

### 从零训练

第一阶段不加拳靶。机器人模仿 NPZ，同时在质量、摩擦、质心和关节偏置变化的条件下学习受推后的恢复动作。

```bash
"$G1" train --motion "$MOTION" --device cuda:0 --num-envs 128 \
  --iterations 20000 --save-every 5000 --output "$OUT/stage1"
```

| 参数 | 用途 |
| --- | --- |
| `--num-envs 128` | 同时仿真的环境数。显存不足可降到 64 或 32，相同轮数下样本量也会减少 |
| `--iterations 20000` | 本次训练轮数。按此设置，前 1000 轮预热，第 12000 轮达到预设推扰强度 |
| `--save-every 5000` | 每 5000 轮额外保存检查点。设为 `0` 时保留首末轮检查点和最终输出 |
| `--recovery-fraction 0.25` | 默认优先抽取约 25% 的受扰恢复片段供策略学习。每回合最多安排一次推扰 |

### 查看训练进度

终端的 `Learning iteration` 表示训练轮次，`Loss/state` 反映世界模型预测误差，`Policy/reward` 显示策略奖励。若 `Mean episode length` 长期偏短，先检查机器人是否在受推前已经失稳。

每次运行会新建实验子目录。结束后查看 `Results` 指向的 `result.json`，其中包含实际推扰次数 `pushes`、网络更新 `updates` 和末轮策略路径 `actor`。请保留整个实验目录，包括记录动作校验值和网络配置的 `run.json`。

<details>
<summary>可选 · 用 CPU 试跑训练和保存流程</summary>

```bash
"$G1" train --motion "$MOTION" --device cpu --compact --num-envs 16 \
  --iterations 300 --save-every 100 --output "$OUT/cpu-test"
```

短训用于检查读写和网络更新，通常不足以学完整段动作。紧凑网络的评测、标定和第二阶段训练也要加 `--compact`。下文以完整网络为例。

</details>

## 选择检查点

在菜单中输入编号。末轮策略位于 `logs/任务名/时间戳/actor.pt`，中间检查点位于 `checkpoints/ckpt_轮次/`。已有其他实验目录时，把下面 `find` 的搜索路径改成对应的第一阶段目录。

```bash
unset ACTOR1 WEIGHTS
mapfile -t models < <(find "$OUT/stage1" -type f -name actor.pt | sort -V)
select ACTOR1 in "${models[@]}"; do
  [[ -f "$ACTOR1" ]] || continue
  WEIGHTS="$(dirname -- "$ACTOR1")"
  ls -lh "$WEIGHTS"/{actor,critic,world_model}.pt
  break
done
```

**评测传文件，第二阶段训练传目录。** `--checkpoint "$ACTOR1"` 加载控制策略。`--init-dir "$WEIGHTS"` 需要同一轮的 `actor.pt`、`critic.pt`、`world_model.pt` 和上级 `run.json`。只有 ONNX 时无法初始化这三个网络。

### 抗扰评测

```bash
"$G1" evaluate --motion "$MOTION" --checkpoint "$ACTOR1" \
  --device cuda:0 --num-envs 32 --speed 0.5 --output "$OUT/eval1"
```

在多个动作时刻测试无扰动和前后左右四个方向的推扰。`--speed 0.5` 表示给基座施加 0.5 m/s 的速度增量。打开评测 `result.json`，对比 `summary.control` 和 `summary.disturbed`。

| 指标 | 怎么读 |
| --- | --- |
| `finished / trials` | 整段动作完成率。回合运行到末帧只代表没有提前终止，仍需检查实际拳路 |
| `failed_before_probe` | 未到预定推扰时刻就结束的次数 |
| `stable_500ms_given_probe` | 在到达测试时刻的回合中，半秒后已稳定且最终做完动作的比例 |

用相同条件比较检查点，优先选择空挥完整、受推后恢复快的策略。

## 第二阶段软拳靶训练

### 设置目标并预览

`PAD_KGF` 的值必须是有限正数，可以带小数。每次训练使用一个目标，每一拳分别计分。**预览、训练和评测都要保留 `--auto-pad`。** 仅传 `--pad-kgf` 会选择随包动作的固定右手靶。下面的预览只读 NPZ，不更新网络。

```bash
"$G1" preview --auto-pad --motion "$MOTION" --pad-kgf "$PAD_KGF"
```

程序用 G1 模型计算双手轨迹，结合出拳速度、方向和手臂伸展幅度识别每一拳。先核对拳数、`hand`、初触帧 `contact_frame` 和靶心 `centre_m`。帧从 0 开始，坐标以仿真环境原点为基准，单位为米。

| 示例设置 | 目标峰值 | 无推扰击打的合格区间 |
| --- | ---: | ---: |
| `PAD_KGF=2.5` | 24.52 N | 2.50～2.75 kgf |
| `PAD_KGF=3.0` | 29.42 N | 3.00～3.30 kgf |
| `PAD_KGF=4.0` | 39.23 N | 4.00～4.40 kgf |

初始靶面从拳端最大伸展点向来拳一侧回退，距离为 `目标力（N）/ 靶面刚度（N/m）`。例如刚度为 1000 N/m 时，3 kgf 对应约 2.94 cm。实际击打能否达标还取决于速度、可用行程和策略控制能力。目标过高可能使拳端无法从正面穿过靶面。

### 用第一阶段空挥校准靶位

```bash
"$G1" preview --auto-pad --motion "$MOTION" --pad-kgf "$PAD_KGF" \
  --init-dir "$WEIGHTS" --device cuda:0 --num-envs 16 \
  --output "$OUT/calibration-${PAD_KGF}kgf"
```

冻结第一阶段策略，在无靶、无推扰的仿真中回放。程序从完整空挥中选出最接近中位轨迹的一次，保留 NPZ 识别的手别和方向，重新计算靶心和初触时刻。对比终端的 `nominal` 和 `calibrated`。

| 无法继续时 | 排查方法 |
| --- | --- |
| 没有可靠出拳或相邻初触不足 6 帧 | 核对采样率、左右手和动作片段。慢拳、格挡和转身可能误判 |
| `teacher_finished / teacher_trials` 低于 80% | 16 次空挥至少要完成 13 次。先提高第一阶段稳定性或换检查点 |
| 无法按目标力度放靶、未从正面越过靶面、初触偏差超过 5 帧或靶心偏移超过 18 cm | 检查动作是否对应同一份 NPZ，目标是否适合当前拳路，调整后重新预览 |

### 启动软靶训练

```bash
"$G1" train --auto-pad --motion "$MOTION" --pad-kgf "$PAD_KGF" \
  --init-dir "$WEIGHTS" --device cuda:0 --num-envs 128 \
  --iterations 20000 --save-every 0 --output "$OUT/stage2-${PAD_KGF}kgf"
```

这里的 20000 轮是第二阶段新增的轮数。程序载入第一阶段权重和归一化状态，重新开始计数和推扰课程。启动时会再次标定，将靶位、力度和参考轨迹写入 `pad_reference.npz`。同一次训练和评测使用固定靶位。第二阶段还会创建一组验证环境，显存占用会增加。显存较小时，可将本阶段的 `--num-envs 128` 改成 `--num-envs 16` 先跑通流程，再根据显存余量逐步增加并行数。

| 目标 | 怎样训练 |
| --- | --- |
| 保持拳路 | 继续模仿原始 NPZ 的全身动作，同时跟踪第一阶段双手位置、速度、手腕和肘部轨迹。约四分之一的回合保留空挥。承压时只放宽击靶手沿靶面法向的偏差 |
| 击中拳靶 | 每一拳在自己的时间窗内启用半径 12 cm 的圆形软靶。指定手从正面压入后，手部受到反力 |
| 控制力度 | 世界模型估算本拳峰值的变化，鼓励峰值接近目标的 102.5%，超过 110% 时增加惩罚。持续顶住靶面不会反复加分。外推回合用于练习恢复平衡 |

### 选择击靶策略

训练中查看 `pad_validation.jsonl`，其中包含空挥、击靶和负 X 方向 0.5 m/s 推扰检查。结束后查看 `result.json` 的 `best_actor` 或 `pad_candidates/manifest.json` 的 `best`。

**若 `best` 为 `null`，本次没有通过筛选的策略。** 先查拳路、完成率和逐拳力度。末轮 `actor.pt` 只供排查。若有合格候选，执行下一行，粘贴终端中“通过拳路和力度筛选的策略”后面的完整路径，不加引号。

```bash
read -r -p '第二阶段候选策略的完整路径  ' ACTOR2
```

## 击靶评测

保留候选所在的整个实验目录。下方命令会读取标定文件中的目标值，分别检查空挥、无推扰击靶和四方向带靶推扰。若手动传入的 `--pad-kgf` 与标定不一致，评测会停止并提示核对。

```bash
"$G1" evaluate --auto-pad --motion "$MOTION" --checkpoint "$ACTOR2" \
  --device cuda:0 --num-envs 32 --speed 0.5 --output "$OUT/eval2"
```

### 怎样测力

仿真每 2 ms 记录一次法向力。接触时按 `F = max(0, 1000 × 压入深度 + 12 × 法向速度)` 计算，深度用米，速度用米每秒，力用牛顿。每一拳单独取峰值，除以 9.80665 得到公斤力。

单次自主击打要同时满足以下三项才算合格。漏靶和中途失稳计入总次数，外推造成的负载不计入自主击打成绩。

1. 初触在标定时刻前后 3 帧内。
2. 峰值在目标的 100%～110% 之间，包含上下限。
3. 整段动作完成。

### 怎样看结果

打开本次评测输出的 `result.json`。

| 字段 | 判断方法 |
| --- | --- |
| `target_kgf`、`target_n`、`target_band_kgf` | 核对本次使用的目标、牛顿换算值和合格区间 |
| `metrics.path_ok` | 空挥、击靶的拳路均在标定容差内。检查出拳和收拳的偏差，空挥还检查伸展时刻 |
| `metrics.completed_rate` | 空挥和击靶完成率均至少 90% |
| `metrics.push_completed_rate` | 四个方向中最低完成率至少 80%。另看各方向的 `stable_at_500ms_and_finished` |
| `cases` 中 `case=pad` 的 `strikes` | 每一拳的 `qualified / trials` 至少 50%。逐次峰值见 `peak_kgf`，初触帧见 `first_frames` |
| `metrics.eligible` | 以上筛选通过时为 `true`。仍需核对每一拳的实际达标率 |

<details>
<summary>直接在终端查看逐拳达标次数</summary>

粘贴刚才独立评测输出的 `result.json` 路径。

```bash
read -r -p '击靶评测 result.json 的完整路径  ' REPORT
"${PYTHON_BIN:-./supermimic/.venv/bin/python}" - "$REPORT" <<'PY'
import json, sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
print("合格区间 kgf", report["target_band_kgf"], "通过筛选", report["metrics"]["eligible"])
pad = next(c for c in report["cases"] if c["case"] == "pad")
for i, s in enumerate(pad["strikes"], 1):
    print(f"第{i}拳 {s['hand']}  达标 {s['qualified']}/{s['trials']}  漏靶 {s['misses']}  "
          f"欠力 {s['below_target']}  过力 {s['above_band']}  错时 {s['off_time']}")
    print("峰值 kgf", [round(x, 3) for x in s["peak_kgf"]])
PY
```

同目录 `pad.npz` 保存原始负载 `loads_n[动作帧, 环境, 物理子步]`。查看 `run.json` 的 `auto_pad.limits_pre_m_return_m_max_m_reach_frames` 可核对拳路容差。

</details>

## 导出策略

只训练了第一阶段时，用已评测的 `actor.pt` 导出无靶策略。同目录下生成 `policy_motion.onnx`。

```bash
"$G1" export --motion "$MOTION" --checkpoint "$ACTOR1"
```

导出击靶策略前，确认独立评测的 `metrics.eligible` 为 `true`，逐拳达标率满足使用要求。候选 `actor_编号.pt` 旁会生成同名 `.onnx`。

```bash
"$G1" export --motion "$MOTION" --checkpoint "$ACTOR2"
```

导出器在 CPU 上比较 PyTorch 与 ONNX Runtime 的 29 维动作输出，校验通过后显示最大绝对误差和文件路径。再次导出会替换同名文件。输入为 `obs`（1 × 1012）和 `time_step`（1 × 1），均为 float32。输出包含 `actions`（1 × 29）及对应帧的参考状态。

本工程的测力结果来自仿真。导出校验只检查数值一致性，跨仿真部署和实机测力需要另行验证。

<details>
<summary>可选 · 固定场景的部署复测与微调</summary>

[transfer/](transfer/) 提供配套示例策略、起步状态和固定靶场景。此工具独立运行，适用于随包动作和匹配的部署数据。目标力度可调，靶位固定。使用支持 OpenMP 的 g++，复制时保留相对链接。

```bash
"$G1" transfer-check --pad-kgf "$PAD_KGF"
"$G1" transfer-demo --pad-kgf "$PAD_KGF"
"$G1" transfer --pad-kgf "$PAD_KGF" --device cuda:0 --output "$OUT/transfer"
```

第一条复测示例策略，第二条在 CPU 上短测，第三条启动独立微调。相关文件包含 [MuJoCo 许可](transfer/simulate/mujoco/LICENSE) 和[第三方说明](transfer/simulate/mujoco/THIRD_PARTY_NOTICES)。

</details>

## 代码导览

| 文件 | 主要内容 |
| --- | --- |
| [run.sh](run.sh) · [train.py](supermimic/src/supermimic/scripts/train.py) | 安装、训练入口、参数和导出 |
| [ufo_robust.py](supermimic/src/supermimic/tasks/ufo_robust.py) · [replay_buffer.py](supermimic/src/supermimic/replay_buffer.py) | 物理随机化、推扰课程和恢复片段采样 |
| [pad_target.py](supermimic/src/supermimic/pad_target.py) · [pad_plan.py](supermimic/src/supermimic/tasks/pad_plan.py) | 力度单位、目标区间、出拳识别和靶位计算 |
| [auto_pad.py](supermimic/src/supermimic/tasks/auto_pad.py) · [pad_stage.py](supermimic/src/supermimic/scripts/pad_stage.py) | 接触反力、拳路模仿、空挥标定和逐拳测力 |
| [supermimic_runner.py](supermimic/src/supermimic/runners/supermimic_runner.py) · [evaluate.py](supermimic/src/supermimic/scripts/evaluate.py) | 网络更新、检查点、抗扰评测和候选筛选 |

默认任务 `SuperMimic-GenCoord-G1-UFO-Robust` 使用 SuperMimic 训练器和 UFO 抗扰配置。独立的 UFO 实现位于 [src/ufo](supermimic/src/ufo)。更多细节见[源码说明](supermimic/README.md)。

## 许可与来源

本工程基于 [SuperMimic](https://github.com/HybridRobotics/supermimic)、[MJLab Research](https://github.com/HybridRobotics/mjlab_research) 和 [RoboParty UFO](https://github.com/Roboparty/UFO/tree/4f1a6f6d31a8e62fb0baef6c7ad0b110d7c3fb82)。分发时请保留 [SuperMimic 许可](supermimic/LICENSE)、[MJLab 许可](mjlab_research/LICENSE) 和 [UFO 的 CC BY-NC 4.0 非商业许可](supermimic/ROBOPARTY_UFO_CC_BY_NC_4_LICENSE.txt)。
