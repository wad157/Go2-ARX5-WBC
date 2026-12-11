# Go2＋ARX5 历史训练复现

两个源码包由 2026 年 11 月 27 日到 12 月 1 日的代码写入和补丁记录重建。
SuperMimic 主干取当时的 `5fb92297ab4fe3d86629d9f0c635334791bb0d5f`，
Go2 任务、启动脚本和测试取对应训练开始前的版本。源码包独立解压运行。
两次历史训练共用原始 `go2_arx5.urdf` 和碰撞网格，见
[机器人资产包](historical-robot.tar.gz)。

| 训练 | 初始化 | 采集步数 | 原始 W&B 日志 |
| --- | --- | ---: | --- |
| [11 月 30 日源码](2026-11-30-source.tar.gz) | 11 月 29 日固定臂 actor，使用 `--init-actor` | 60,001 | `nm2nfj7t`，6,001 次日志更新，正常退出 |
| [12 月 1 日源码](2026-12-01-source.tar.gz) | 11 月 30 日全身 actor，使用 `--init-wbc-actor` | 250,001 | `zihqg3wp`，25,001 次日志更新，正常退出 |

两次都使用 256 个环境、seed 42、`cuda:0` 和 `TORCHDYNAMO_DISABLE=1`。
MuJoCo 步长为 0.005 秒，控制每 4 个仿真步更新一次，接触为
`pyramidal`，`impratio=1`。两次日志的依赖列表 SHA-256 相同。
已保存 [W&B 依赖清单](historical-requirements.txt)、源码包内的 `uv.lock`
以及 [源码、资产和权重校验表](SHA256SUMS)。历史环境使用 Python 3.13，
MjLab 取 [`379c55e88b1dec73f93943e524a879b2ebbf45c5`](https://github.com/HybridRobotics/mjlab_research/tree/379c55e88b1dec73f93943e524a879b2ebbf45c5)。

## 在原训练机复跑

在 SuperMimic 根目录执行。以下命令复用该机原有的 Python 环境，解压后的
源码目录各自保存新一轮权重和日志。已有历史权重通过绝对路径读取。

```bash
repo="$PWD"
archives="$repo/docs/reproducibility/go2-arx5"
sha256sum -c "$archives/SHA256SUMS"

history_dir="$(mktemp -d "$HOME/go2-history.XXXXXX")"
mkdir -p "$history_dir/robot"
tar -xzf "$archives/historical-robot.tar.gz" -C "$history_dir/robot"
for day in 2026-11-30 2026-12-01; do
  mkdir -p "$history_dir/$day"
  tar -xzf "$archives/$day-source.tar.gz" -C "$history_dir/$day"
  ln -s "$repo/.venv" "$history_dir/$day/.venv"
done
models="$repo/logs/Go2ARX5-FixedArm-Locomotion"
```

11 月 30 日，从原来验证过的固定臂权重初始化。

```bash
(
  cd "$history_dir/2026-11-30"
  PYTHONPATH="$PWD/src" TORCHDYNAMO_DISABLE=1 ./train_go2_arx5.sh \
    --urdf "$history_dir/robot/go2_arx5.urdf" \
    --device cuda:0 --num-envs 256 --seed 42 --steps 60001 \
    --init-actor "$models/2026-11-29_14-24-58/actor.pt"
)
```

12 月 1 日，从原始 11 月 30 日全身权重初始化。

```bash
(
  cd "$history_dir/2026-12-01"
  PYTHONPATH="$PWD/src" TORCHDYNAMO_DISABLE=1 ./train_go2_arx5.sh \
    --urdf "$history_dir/robot/go2_arx5.urdf" \
    --device cuda:0 --num-envs 256 --seed 42 --steps 250001 \
    --init-wbc-actor "$models/2026-11-30_14-33-36/actor.pt"
)
```

如需预先检查启动，把上面的设备、环境数和步数分别改为
`--device cpu --num-envs 1 --steps 2 --smoke`，并加环境变量
`WANDB_MODE=disabled`。在另一台机器重建环境时，把固定提交的
`mjlab_research` 放在两个解压目录的同级，再在各源码目录使用 `uv sync --frozen`。

## 复现验证

- 11 月 30 日和 12 月 1 日的历史源码分别通过 27 项和 34 项原有测试，各跳过 2 项；
  两个 CPU 训练入口均完成了短跑。
- 两轮 CPU 短跑保存的初始 actor 与各自 GPU 原始训练的 `actor_initial.pt`
  均为 44/44 个张量完全一致。12 月 1 日的初始 actor 与 11 月 30 日最终
  actor 的 44/44 个张量也完全一致。
- 原始训练目录没有保存源码哈希。训练代码已按编辑记录重建并冻结。
  完整 GPU 重跑及最终权重的逐位一致性待验证。
