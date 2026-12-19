# SuperMimic · G1 出拳

请从[工作区根目录](../README.md)执行 `./run.sh setup` 和 `./run.sh train`。根目录同时包含配套的 MJLab、G1 模型和参考轨迹。请整体解压或复制，保持相对目录结构。

## 训练流程

1. [train.py](src/supermimic/scripts/train.py) 接收 `run.sh` 传入的 `preview`、`smoke`、`train`、`export` 或 `evaluate`。按任务 ID 训练也从这里进入，两种方式共用 `TrainConfig` 和 `SuperMimicRunner`。
2. [ufo_robust.py](src/supermimic/tasks/ufo_robust.py) 加载 G1 抗扰配置，读取 50 Hz 轨迹，把推扰对齐到当前回合的动作帧。[punch_pad.py](src/supermimic/tasks/punch_pad.py) 继承抗扰关节动作，按需启用虚拟拳靶、测力与训练目标。
3. [supermimic_runner.py](src/supermimic/runners/supermimic_runner.py) 从 MJLab 采样，写入 [replay_buffer.py](src/supermimic/replay_buffer.py)。世界模型采样排除跨越外部推扰的转移，策略训练可提高受扰后片段的采样比例。
4. [world_model_env.py](src/supermimic/envs/world_model_env.py) 提供共享的多帧观测和终止判断。[wm_learner.py](src/supermimic/learners/wm_learner.py) 更新动力学模型，[policy_learner.py](src/supermimic/learners/policy_learner.py) 更新策略和价值网络。
5. [exporter.py](src/supermimic/runners/exporter.py) 将训练得到的策略和参考轨迹导出为 `policy_motion.onnx`，并对照原策略检查 29 维动作。
6. [evaluate.py](src/supermimic/scripts/evaluate.py) 统计动作完成与受扰恢复情况。使用拳靶目标训练时，同一套评测逻辑用于筛选候选策略。

[ufo_full.py](src/supermimic/ufo_full.py) 提供独立 UFO 训练和恢复控制接口。默认出拳训练使用 SuperMimic 世界模型和 UFO 抗扰配置，不会启动独立的 FB-CPR-Aux 或 TeCH 训练。

## 自动软靶

第一阶段只训练无靶抗扰策略。第二阶段通过 `--auto-pad --init-dir 权重目录 --pad-kgf K` 单独启动，K 是目标公斤力，可使用小数。完整操作见[根目录训练说明](../README.md#第二阶段软拳靶训练)。

- [pad_target.py](src/supermimic/pad_target.py) 定义公斤力换算和合格区间。[pad_plan.py](src/supermimic/tasks/pad_plan.py) 从 NPZ 检测每一拳，根据目标力和实际空挥标定靶位。
- [auto_pad.py](src/supermimic/tasks/auto_pad.py) 计算手部反力、轨迹代价和峰值奖励。[pad_stage.py](src/supermimic/scripts/pad_stage.py) 保存标定、核对评测目标并逐拳统计。候选策略只有同时通过拳路、完成率和力度检查才参与排名。
- [punch_pad.py](src/supermimic/tasks/punch_pad.py) 提供接触记录器和独立的固定右手靶。使用固定靶时，`--pad-kgf K --pad-objective` 启用指定目标，按目标上下 10% 计分。自动靶和部署微调按目标的 100%～110% 计分。

## 固定场景部署微调

[train_transfer.py](src/supermimic/scripts/train_transfer.py) 通过 [transfer_runner.py](src/supermimic/runners/transfer_runner.py) 调用[策略搜索和 C++ 回放](src/supermimic/transfer/)。此入口只适用于起步数据、策略网络和参考动作相匹配的场景。用 `--pad-kgf K` 设置复测和微调目标。需要提取部署起步状态时，使用 [capture_transfer.py](src/supermimic/scripts/capture_transfer.py)。

## 版本与修改

保留了上游 SuperMimic 的训练器、回放缓冲区、通用训练入口、导出工具和算法源码。本版为 Python 3.11 改写了两处类型声明，增加小批量和紧凑网络选项、按实际轮次记录日志及保存检查点，统一使用本地动作。UFO 的 G1 XML 通过相对路径共用 MJLab 网格，六个专用腕部网格单独保留。单元测试的校准输入保存在 `tests/fixtures/`。

- [HybridRobotics / SuperMimic](https://github.com/HybridRobotics/supermimic) 与 [MJLab Research](https://github.com/HybridRobotics/mjlab_research) 的源码分别附带 [SuperMimic 许可](LICENSE) 和 [MJLab 许可](../mjlab_research/LICENSE)。
- [RoboParty / UFO](https://github.com/Roboparty/UFO/tree/4f1a6f6d31a8e62fb0baef6c7ad0b110d7c3fb82) 提供抗扰配置和完整算法源码，附带 [CC BY-NC 4.0](ROBOPARTY_UFO_CC_BY_NC_4_LICENSE.txt)。本包仅配套 G1 机器人资源。
- 上游致谢包括 [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE)、[robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) 和 [DreamerV3](https://github.com/danijar/dreamerv3)。
