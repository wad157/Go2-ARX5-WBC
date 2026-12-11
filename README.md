# Go2 + ARX5 全身控制（SuperMimic × RoboHarness）

Unitree Go2 四足 + ARX5 六轴机械臂（18 个驱动关节；策略 50 Hz，PD 200 Hz）的全身控制：

- **训练**：`src/supermimic/go2_arx5/` —— 在 [SuperMimic](https://github.com/HybridRobotics/supermimic) 的可微世界模型上做 BPTT actor–critic，命令同时包含基座速度与夹爪 6D 位姿。
- **Harness**：`sim/go2_arx5/` —— Isaac Sim 5.1 搬运场景与 RoboHarness V1 工具链的 zero-shot 评估入口。

## 演示

<video src="docs/demo/transport.mp4" controls width="720"></video>

若上方无法播放：[docs/demo/transport.mp4](docs/demo/transport.mp4)

Isaac Sim 5.1 搬运场景回放：靠近 → 抓取 → 收臂 → 搬运 → 放置，由
`sim/go2_arx5/run_roboharness_wbc.sh --backend isaac` 生成。

## 目录

| 路径 | 内容 |
|---|---|
| `src/supermimic/go2_arx5/` | Go2+ARX5 任务：命令与课程、奖励、终止、结构化探索、负载微调、训练与评估入口 |
| `src/supermimic/` 其余部分 | 上游 SuperMimic 核心：状态表示、世界模型、BPTT/GAE、replay、runner |
| `sim/go2_arx5/` | Isaac Sim 可视化与 RoboHarness V1 zero-shot 评估 harness |
| `checkpoints/go2-arx5-wbc-2026-12-01/` | 已验证的全身策略 `actor.pt`（另有 `critic.pt`、`world_model.pt`） |
| `docs/` | 训练策略对比与接入分析（`training-strategies-vs-roboharness.zh-CN.md`） |
| `train_go2_arx5.sh` | 训练/评估入口脚本 |

## 环境

```bash
# pyproject 里 mjlab 是同级目录的 editable 路径依赖
git clone git@github.com:HybridRobotics/mjlab_research.git ../mjlab_research
uv sync
```

机器人 URDF 与网格已随仓库放在 `sim/go2_arx5/assets/robot/`（上游许可见
`sim/go2_arx5/THIRD_PARTY_NOTICES.md`）。如需重新拉取并按 `assets.lock.json` 校验：

```bash
bash sim/go2_arx5/scripts/fetch_assets.sh
python3 sim/go2_arx5/scripts/prepare_assets.py
```

## 训练

```bash
# 阶段 1：固定臂走路，从零训练（默认 40,001 采集步）
bash train_go2_arx5.sh --stage locomotion

# 阶段 2：全身（基座速度 + 夹爪 6D 位姿），从固定臂 checkpoint 热启动（默认 400,001 步）
bash train_go2_arx5.sh --stage whole-body --init-actor <locomotion>/actor.pt

# 阶段 3：腕部负载微调，只训最后一层（默认 20,001 步，lr 1e-5）
bash train_go2_arx5.sh --init-wbc-actor <whole-body>/actor.pt
```

URDF 默认取仓库内的 `sim/go2_arx5/assets/robot/go2_arx5_wbc.urdf`，可用环境变量 `GO2_ARX5_URDF` 覆盖。

## 评估

```bash
bash train_go2_arx5.sh --evaluate checkpoints/go2-arx5-wbc-2026-12-01/actor.pt --eval-suite all
bash train_go2_arx5.sh --evaluate checkpoints/go2-arx5-wbc-2026-12-01/actor.pt --eval-suite robustness
bash train_go2_arx5.sh --evaluate checkpoints/go2-arx5-wbc-2026-12-01/actor.pt \
  --eval-suite gripper_workspace --eval-targets 512
```

## Harness

```bash
bash sim/go2_arx5/run_roboharness_wbc.sh --setup-v1        # 首次：安装官方 V1 插件环境
bash sim/go2_arx5/run_roboharness_wbc.sh --probe
export OMNI_KIT_ACCEPT_EULA=YES
bash sim/go2_arx5/run_roboharness_wbc.sh --smoke-isaac --gpu 0
bash sim/go2_arx5/run_roboharness_wbc.sh --backend isaac --gpu 0
```

默认使用仓库内的 `checkpoints/go2-arx5-wbc-2026-12-01/actor.pt`，可用 `--actor` 覆盖。

细节见 `sim/go2_arx5/README.md`。

## 上游与许可

- SuperMimic（Apache-2.0）：`LICENSE`；上游 README 存于 `docs/upstream-supermimic-README.md`。
- RoboHarness（MIT）：`sim/go2_arx5/LICENSE-RoboHarness`。
- UMI-on-Legs（MIT）、Unitree Go2 description（BSD-3）、ARX5 meshes（MIT）：资产不随仓库分发，
  来源、commit 与哈希见 `sim/go2_arx5/assets.lock.json` 和 `sim/go2_arx5/THIRD_PARTY_NOTICES.md`。
