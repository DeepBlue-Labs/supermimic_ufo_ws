# Unitree G1 全身动作跟踪、抗扰与软拳靶训练

给定一段 50 Hz 的参考动作，G1 先学习在受推后保持平衡、继续做完动作，再练习沿原来的拳路按时击靶。

![MuJoCo 原生查看器中，G1 抬手、右拳击出并收回，左侧保留仿真控制面板](docs/media/g1-punch-preview.gif)

**MuJoCo 仿真回放**　动图直接录自 MuJoCo Viewer 窗口，展示随包策略在[固定场景](transfer/assets/supermimic_g1/scene_29dof.xml)中的出拳和收势。软靶通过反力作用在右手上，画面中没有实体靶盘。可运行 `./run.sh transfer-check --pad-kgf 3.0` 复测示例策略的击打峰值。

[首次运行](#首次运行) · [抗扰训练](#第一阶段抗扰训练) · [选择检查点](#选择检查点) · [软拳靶训练](#第二阶段软拳靶训练) · [击靶评测](#击靶评测) · [导出策略](#导出策略) · [接入新动作](#接入新动作) · [来源与许可](#来源与许可)

本工程使用 [SuperMimic](https://github.com/HybridRobotics/supermimic) 学习全身动作，在 [MJLab](https://github.com/HybridRobotics/mjlab_research) 中加入 [UFO](https://github.com/Roboparty/UFO/tree/4f1a6f6d31a8e62fb0baef6c7ad0b110d7c3fb82) 的物理参数随机化和推扰训练。策略根据最近 4 帧的本体观测和参考动作目标，输出 G1 的 29 维关节动作。

两个阶段分别启动，使用同一份 NPZ。只练动作跟踪和抗扰时，第一阶段评测通过后即可[导出策略](#导出策略)。练习击靶时，再用第一阶段的三个网络启动第二阶段。**目标力度可调**，同一动作换力度时可以复用第一阶段的检查点。

## 首次运行

推荐从 **Ubuntu 22.04、NVIDIA GPU 和随包动作** 开始。仓库包含 G1 模型、网格、参考轨迹和训练代码。从零训练无需已有权重或实机。

准备 Linux x86_64、Bash、支持 CUDA 12.8 的 NVIDIA 驱动、EGL 和 OpenGL。安装工具可选 uv 或带 pip 的 Python 3。首次安装需要访问 PyPI、PyTorch 和 GitHub，建议预留至少 25 GB。其他环境见[安装与调试](#安装与调试)。

使用有仓库访问权限的 GitHub 账号克隆工程。已经下载源码时，直接进入含 [run.sh](run.sh) 的根目录，从 `nvidia-smi` 开始执行。

```bash
git clone https://github.com/DeepBlue-Labs/supermimic_ufo_ws.git
cd supermimic_ufo_ws
nvidia-smi
df -h . /tmp
unset PYTHON_BIN
./run.sh setup
./run.sh preview
./run.sh smoke --device cuda:0 --num-envs 4
```

`setup` 按 [uv.lock](supermimic/uv.lock) 创建 `supermimic/.venv`，使用 Python 3.11、PyTorch 2.11.0+cu128、MuJoCo 3.16.0 和 MuJoCo Warp 3.16.0。后续命令自动使用该环境。

- **动作预览**　`preview` 应显示 151 帧、29 个关节、50 Hz。`plan.peak` 是安排推扰时参考的关节速度峰值帧。拳端接触时刻由第二阶段单独计算。
- **训练自检**　`smoke` 用小网络运行 16 轮，首次运行需要编译仿真内核。确认实际推扰次数大于零，且策略、价值网络、世界模型均有更新。正式训练从零开始。

### 选择参考动作

后续命令在同一个 Bash 终端中运行。每次打开新终端，先进入仓库根目录，重新设置下面两个变量。使用自己的 NPZ 时，先核对[动作格式](#接入新动作)。

```bash
MOTION="$PWD/motions/chuquan_1209.npz"
OUT="$PWD/runs/$(basename "$MOTION" .npz)"
./run.sh preview --motion "$MOTION"
```

每次训练和评测都会在指定输出目录下新建实验子目录。保留整个实验目录，后续要用到 `run.json` 中的动作校验值和网络配置。

## 第一阶段抗扰训练

训练时先让 G1 空挥。仿真会改变质量、摩擦、质心和关节偏置，并在动作的不同时间施加推扰。机器人要在受推后重新站稳，继续跟踪参考动作。

```bash
./run.sh train --motion "$MOTION" --device cuda:0 --num-envs 128 \
  --iterations 20000 --save-every 5000 --output "$OUT/stage1"
```

| 参数 | 作用 |
|---|---|
| `--num-envs 128` | 同时运行 128 个仿真环境。显存不足可降到 64 或 32，同样轮数下采集的样本也会减少 |
| `--iterations 20000` | 本次训练 20000 轮。按此设置，前 1000 轮预热，第 12000 轮达到预设推扰强度 |
| `--save-every 5000` | 每 5000 轮额外保存一次检查点。设为 `0` 时仍保留首末轮检查点和最终输出 |
| `--recovery-fraction 0.25` | 默认优先抽取约 25% 的受扰恢复片段供策略学习。每回合最多安排一次推扰 |

终端中的 `Learning iteration` 显示轮次，`Loss/state` 反映世界模型预测误差，`Policy/reward` 显示策略奖励。若 `Mean episode length` 长期偏短，先检查机器人是否在受推前就已失稳。

训练结束后，打开终端 `Results` 指向的 `result.json`。其中 `pushes` 记录实际推扰次数，`updates` 记录三个网络的更新，`actor` 指向末轮策略。

## 选择检查点

在下面的菜单中输入编号。末轮策略位于 `logs/任务名/时间戳/actor.pt`，中间检查点位于 `checkpoints/ckpt_轮次/`。如果权重放在其他位置，先修改 `find` 的搜索目录。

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

- **评测和导出**　`--checkpoint "$ACTOR1"` 读取选中的策略文件。
- **第二阶段训练**　`--init-dir "$WEIGHTS"` 读取同一轮的 `actor.pt`、`critic.pt`、`world_model.pt`，并向上查找 `run.json`。单个 ONNX 文件无法恢复这三个网络。

### 验证受推后的恢复能力

```bash
./run.sh evaluate --motion "$MOTION" --checkpoint "$ACTOR1" \
  --device cuda:0 --num-envs 32 --speed 0.5 --output "$OUT/eval1"
```

评测在多个动作时刻分别测试无推扰和前、后、左、右四向推扰。`--speed 0.5` 表示给基座施加 0.5 m/s 的速度增量。对比 `result.json` 中的 `summary.control` 和 `summary.disturbed`。

| 指标 | 如何判断 |
|---|---|
| `finished / trials` | 做完整段动作的比例。回合运行到末帧后，还需核对实际拳路 |
| `failed_before_probe` | 到预定推扰时刻之前已经结束的次数 |
| `stable_500ms_given_probe` | 在到达测试时刻的回合中，半秒后已稳定且最终做完动作的比例 |

用相同的动作、推扰速度和并行数比较检查点。优先选择空挥完整、受推后恢复快的策略。换检查点时重新运行上面的菜单和评测命令。

## 第二阶段软拳靶训练

沿用第一阶段的 `MOTION` 和 `WEIGHTS`。程序先用 NPZ 识别每一拳的出拳手、初触时刻和靶心位置，再用选中的策略做空挥校准。

### 设置力度和预览靶位

下例把目标峰值设为 **3 kgf（公斤力）**。改成 `PAD_KGF=2.5` 或其他有限正数即可更换目标。每次训练设置一个目标，每一拳单独计分。

```bash
PAD_KGF=3.0
./run.sh preview --auto-pad --motion "$MOTION" --pad-kgf "$PAD_KGF"
```

**出拳手和接触时间**　程序根据 G1 的关节位置和根节点姿态计算双手轨迹，结合手速、方向和手臂伸展幅度识别每一拳。以[示例动作](motions/chuquan_1209.npz)和 3 kgf 为例，输出中 `hand` 为 `right`，`contact_frame` 约为 76.33（1.53 秒），`reach_frame` 为 81。帧从 0 开始。这里的初触时间由 NPZ 估算，正式训练时还会用第一阶段的实际空挥校准。

**靶位和压入行程**　`centre_m` 是相对于仿真环境原点的靶心坐标，单位为米。程序从拳端最大伸展点向来拳一侧回退一段距离，给拳头留出压入软靶的行程。初始回退距离等于目标力除以靶面刚度，刚度为 1000 N/m。

| 示例设置 | 目标峰值 | 初始回退距离 | 无推扰击打的合格区间 |
|---|---:|---:|---:|
| `PAD_KGF=2.5` | 24.52 N | 2.45 cm | 2.50～2.75 kgf |
| `PAD_KGF=3.0` | 29.42 N | 2.94 cm | 3.00～3.30 kgf |
| `PAD_KGF=4.0` | 39.23 N | 3.92 cm | 4.00～4.40 kgf |

自动放靶的预览、训练和评测都要保留 `--auto-pad`。单独传 `--pad-kgf` 会选择随包动作的固定右手靶。自动靶预览和训练省略力度参数时默认使用 3 kgf。换力度后从本节重新预览、校准和训练。

### 用实际空挥校准

```bash
./run.sh preview --auto-pad --motion "$MOTION" --pad-kgf "$PAD_KGF" \
  --init-dir "$WEIGHTS" --device cuda:0 --num-envs 16 \
  --output "$OUT/calibration-${PAD_KGF}kgf"
```

程序冻结第一阶段策略，在无靶、无推扰的仿真中回放 16 次。从完整空挥里选出最接近中位轨迹的一次，保留 NPZ 识别的出拳手和方向，重新计算靶心与初触时刻。

对比终端中的 `nominal` 和 `calibrated`。16 次空挥至少要完成 13 次。若拳端未从正面穿过靶面、初触偏差超过 5 帧或靶心偏移超过 18 cm，程序会停止标定。此时先核对动作和检查点，再检查目标力度所需的行程。

### 带靶训练

```bash
./run.sh train --auto-pad --motion "$MOTION" --pad-kgf "$PAD_KGF" \
  --init-dir "$WEIGHTS" --device cuda:0 --num-envs 128 \
  --iterations 20000 --save-every 0 --output "$OUT/stage2-${PAD_KGF}kgf"
```

这里的 20000 轮是第二阶段新增的训练轮数。程序载入三个网络和归一化状态，重新开始推扰训练。启动时会再次标定，将靶位、目标力度和参考轨迹写入 `pad_reference.npz`。这次训练和后续评测共用固定靶位。

- **保持拳路**　继续模仿 NPZ 的全身动作，同时跟踪第一阶段的拳端位置与速度、手腕和肘部轨迹。约四分之一的回合保留空挥。接触时只放宽击靶手沿靶面法向的偏差。
- **施加反力**　每一拳只在自己的时间窗内启用半径 12 cm 的圆形软靶。指定手从正面压入时，仿真向手部施加反力。
- **控制力度**　每拳峰值越接近目标的 102.5%，力度奖励越高。超过 110% 时会增加惩罚。持续顶住靶面不会反复加分。能否达到目标还取决于出拳速度、可用行程和策略控制能力。

### 选择击靶策略

训练期间，`pad_validation.jsonl` 记录空挥、击靶和沿负 X 方向 0.5 m/s 推扰的检查结果。训练结束后，查看 `result.json` 的 `best_actor` 或 `pad_candidates/manifest.json` 的 `best`。

若 `best` 为 `null`，本次没有通过筛选的策略。可用末轮 `actor.pt` 排查偏差。若有合格候选，执行下行命令，粘贴终端中“通过拳路和力度筛选的策略”后面的完整路径，不加引号。

```bash
read -r -p '第二阶段候选策略的完整路径  ' ACTOR2
```

## 击靶评测

保留候选所在的整个实验目录。独立评测从 `pad_reference.npz` 读取训练目标，分别测试空挥、无推扰击靶和前后左右四向带靶推扰。手动传入的 `--pad-kgf` 与标定值不一致时，评测会停止。

```bash
./run.sh evaluate --auto-pad --motion "$MOTION" --checkpoint "$ACTOR2" \
  --device cuda:0 --num-envs 32 --speed 0.5 --output "$OUT/eval2"
```

### 从接触力判断是否达标

仿真每 2 ms 记录一次靶面法向力。有效接触时，力由压入深度和压入速度共同决定。深度用米，速度用米每秒，先算出牛顿，再将每拳峰值换算成公斤力。

```text
法向力（N） = max(0, 1000 × 压入深度 + 12 × 法向速度)
峰值（kgf） = 这次击打的最大法向力 / 9.80665
```

以 3 kgf 为例，若峰值为 30 N，换算后约为 3.06 kgf，落在 3.00～3.30 kgf 的合格区间内。这一拳还需在标定时刻前后 3 帧内初触，并做完整段动作，才算达标。漏靶和中途失稳计入总次数，受推产生的负载不计入自主击打成绩。

### 查看逐拳结果

打开本次评测的 `result.json`，先核对 `target_kgf`、`target_n` 和 `target_band_kgf`，再逐项查看筛选结果。

| 字段 | 通过条件 |
|---|---|
| `metrics.path_ok` | 空挥和击靶的拳路都在标定容差内。检查出拳和收拳偏差，空挥还检查伸展时刻 |
| `metrics.completed_rate` | 空挥和击靶的完成率均至少 90% |
| `metrics.push_completed_rate` | 四个推扰方向中最低完成率至少 80%。另看每个方向的 `stable_at_500ms_and_finished` |
| `cases` 中 `case=pad` 的 `strikes` | 每一拳的 `qualified / trials` 均至少 50%。逐次峰值见 `peak_kgf`，初触帧见 `first_frames` |
| `metrics.eligible` | 上述条件全部满足时为 `true` |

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

**无靶动作**　只做第一阶段时，选用已评测的 `actor.pt`。导出文件 `policy_motion.onnx` 保存在策略同目录。

```bash
./run.sh export --motion "$MOTION" --checkpoint "$ACTOR1"
```

**击靶动作**　先确认独立评测的 `metrics.eligible` 为 `true`，并核对逐拳达标率是否满足使用要求。导出文件与候选 `actor_编号.pt` 同目录、同名，扩展名为 `.onnx`。

```bash
./run.sh export --motion "$MOTION" --checkpoint "$ACTOR2"
```

导出器在 CPU 上比较 PyTorch 和 ONNX Runtime 的 29 维动作输出，校验通过后显示最大绝对误差和文件路径。再次导出会替换同名文件。

| 接口 | 形状与用途 |
|---|---|
| `obs` | float32，`[1, 1012]`，策略观测 |
| `time_step` | float32，`[1, 1]`，当前参考动作帧 |
| `actions` | `[1, 29]`，关节动作。模型还输出该帧的参考状态 |

ONNX 校验只检查数值一致性。本工程测得的是仿真接触力，跨仿真部署和实机测力需要另行验证。

<details>
<summary>固定场景的部署复测与微调</summary>

[transfer/](transfer/) 包含与随包动作匹配的两份示例策略、起步状态和固定靶场景。这个工具独立运行，靶位固定，目标力度可调。准备支持 OpenMP 的 g++，保留仓库中的相对链接。

```bash
./run.sh transfer-check --pad-kgf "$PAD_KGF"
./run.sh transfer-demo --pad-kgf "$PAD_KGF"
./run.sh transfer --pad-kgf "$PAD_KGF" --device cuda:0 --output "$OUT/transfer"
```

第一条复测配套策略，第二条在 CPU 上短测，第三条启动微调。接入其他部署场景需要重新准备匹配的起步数据和权重，见[固定场景部署微调](supermimic/README.md#固定场景部署微调)。

</details>

## 接入新动作

每个 NPZ 保存一段 50 Hz 的 G1 动作，至少 35 帧。把文件放在 `motions/` 下，保留随包示例。将[选择参考动作](#选择参考动作)中的 `MOTION` 改为新路径，重新设置 `OUT` 并运行预览。下面的 T 表示帧数，所有数值都应有限。

| 字段 | 形状和约定 |
|---|---|
| `fps`、`joint_names` | 帧率和 29 个关节名，名称与顺序须和 [G1 模型](mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml)一致 |
| `joint_pos`、`joint_vel` | 关节位置和速度，均为 `[T, 29]` |
| `root_pos_w`、`root_quat_w` | 世界坐标系下根节点的位置 `[T, 3]` 和姿态 `[T, 4]`。单位四元数按 `wxyz` 排列 |
| `root_lin_vel_w`、`root_ang_vel_w` | 世界坐标系下根节点的线速度和角速度，均为 `[T, 3]` |

- **普通全身动作**　运行[第一阶段](#第一阶段抗扰训练)，用受推后的稳定性和动作完成率选择策略。
- **单拳或连续出拳**　先用 [`preview --auto-pad`](#设置力度和预览靶位) 检查拳数、左右手和先后顺序。慢拳、格挡或转身可能被误判。未检出可靠出拳或相邻初触不足 6 帧时，先检查动作片段和采样率。
- **更换参考文件**　同一动作的两个阶段必须使用同一份 NPZ。即使文件名相同，内容改变后也要重新核对动作校验值和第一阶段权重。

## 安装与调试

`./run.sh --help` 列出所有入口，`./run.sh train --help` 显示训练参数。

| 遇到的问题 | 排查方法 |
|---|---|
| 下载或安装中断 | 用 `./run.sh setup --dry-run` 查看计划。自动下载 Python 需要访问 `releases.astral.sh`。已有 Python 3.11 时可指定 `UV_PYTHON="$(command -v python3.11)" ./run.sh setup` |
| 系统缺少图形库 | 在 Ubuntu 上可用 `sudo apt install libegl1 libgl1 libglfw3` 补齐。建议使用 glibc 2.34 或更新版本，便于安装预编译包 |
| 磁盘不足 | `UV_CACHE_DIR` 控制依赖缓存位置。训练和评测的 `--output` 控制实验输出位置 |
| 显存不足 | 第二阶段会额外创建验证环境。可将 `--num-envs 128` 调成 `--num-envs 16` 先跑通，再逐步增加并行数 |
| 已经有完整环境 | 用 `export PYTHON_BIN="$(command -v python)"` 指定解释器。切回项目环境时执行 `unset PYTHON_BIN` |
| 使用压缩包 | 执行 `tar -xzf supermimic_ufo_ws.tar.gz` 后进入工程根目录。复制时保留相对链接。若脚本没有执行权限，运行 `chmod +x run.sh` |

<details>
<summary>检查 CUDA 和显卡访问权限</summary>

```bash
./supermimic/.venv/bin/python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
print(torch.zeros(1, device="cuda:0"))
PY
```

应显示显卡型号和 CUDA 张量。如果 `nvidia-smi` 正常但创建张量失败，检查驱动、设备访问权限和动态库路径。加载过 ROS 或其他训练环境时，可换一个干净的终端重试。

</details>

<details>
<summary>在 CPU 上验证训练和保存流程</summary>

先[设置动作路径](#选择参考动作)，再执行下方命令。短训用于验证仿真、推扰、网络更新和检查点写入。

```bash
./run.sh smoke --device cpu --motion "$MOTION" --num-envs 4
./run.sh train --motion "$MOTION" --device cpu --compact --num-envs 16 \
  --iterations 300 --save-every 100 --output "$OUT/cpu-test"
```

使用紧凑网络的权重时，后续评测、空挥标定和第二阶段训练也要加 `--compact`。CPU 自检只验证 CPU 路径。

</details>

<details>
<summary>训练入口和实现文件</summary>

| 文件 | 主要内容 |
|---|---|
| [train.py](supermimic/src/supermimic/scripts/train.py) · [evaluate.py](supermimic/src/supermimic/scripts/evaluate.py) | 加载动作、配置训练、评测和导出 |
| [ufo_robust.py](supermimic/src/supermimic/tasks/ufo_robust.py) · [replay_buffer.py](supermimic/src/supermimic/replay_buffer.py) | 物理随机化、推扰计划和受扰恢复片段采样 |
| [pad_target.py](supermimic/src/supermimic/pad_target.py) · [pad_plan.py](supermimic/src/supermimic/tasks/pad_plan.py) | 力度换算、出拳识别、靶位计算 |
| [auto_pad.py](supermimic/src/supermimic/tasks/auto_pad.py) · [pad_stage.py](supermimic/src/supermimic/scripts/pad_stage.py) | 接触反力、拳路模仿、空挥标定和逐拳测力 |
| [supermimic_runner.py](supermimic/src/supermimic/runners/supermimic_runner.py) | 网络更新、检查点保存和候选筛选 |

默认任务 `SuperMimic-GenCoord-G1-UFO-Robust` 使用 SuperMimic 训练器和 UFO 抗扰配置。独立的 UFO 实现位于 [src/ufo](supermimic/src/ufo)。更多细节见[源码说明](supermimic/README.md)。

</details>

## 来源与许可

- 全身动作跟踪、世界模型和策略训练基于 [HybridRobotics / SuperMimic](https://github.com/HybridRobotics/supermimic)。本工程增加本地动作加载、分阶段训练和击靶评测。[代码改动说明](supermimic/README.md#版本与修改) · [Apache 2.0 许可](supermimic/LICENSE)
- 仿真环境和 [G1 模型](mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1) 来自 [HybridRobotics / MJLab Research](https://github.com/HybridRobotics/mjlab_research)，该项目在 [MJLab](https://github.com/mujocolab/mjlab) 上扩展了动作跟踪功能。[MJLab 许可（Apache 2.0）](mjlab_research/LICENSE)
- 物理参数随机化和推扰逻辑参考 [RoboParty / UFO 的 `4f1a6f6` 版本](https://github.com/Roboparty/UFO/tree/4f1a6f6d31a8e62fb0baef6c7ad0b110d7c3fb82)，适配代码见 [ufo_robust.py](supermimic/src/supermimic/tasks/ufo_robust.py)。UFO 采用 [CC BY-NC 4.0（署名、非商业性使用）](supermimic/ROBOPARTY_UFO_CC_BY_NC_4_LICENSE.txt)。[math.py](supermimic/src/ufo/math.py#L1-L9) 另有 NVIDIA 的授权限制，使用或再分发该文件前请核对文件头声明。
- 首页动图录自 MuJoCo 原生查看器，回放[示例策略](transfer/)在[固定场景复测](supermimic/src/supermimic/transfer/sim.py)中产生的仿真状态。示例动作、部署起步状态和场景文件可用 [profile.json](transfer/profile.json) 中的 SHA-256 核对。两份示例策略的校验方法见[资源校验测试](supermimic/tests/test_transfer.py#L56-L70)。仓库未单独列明示例动作和权重的使用许可。
- 固定场景复测随附 [MuJoCo 3.3.6](https://github.com/google-deepmind/mujoco/releases/tag/3.3.6) 的头文件和动态库。[Apache 2.0 许可](transfer/simulate/mujoco/LICENSE) · [第三方声明](transfer/simulate/mujoco/THIRD_PARTY_NOTICES)
