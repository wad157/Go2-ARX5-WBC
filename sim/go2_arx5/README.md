# Go2 + ARX5 Isaac Sim 可视化平台

在现有 **Isaac Sim 5.1** 环境中加载单台 **Unitree Go2 + ARX5** 移动操作平台，支持命名关节姿态、相机预设、无头截图和 GUI 查看。硬件组合与安装偏置参考 [UMI-on-Legs](https://github.com/real-stanford/umi-on-legs)。

## 范围

- **只做资产与场景可视化**：加载组合机器人、摆关节姿态、渲染截图、交互查看。
- **不包含**：RL 训练、四足步态/全身控制器、遥操作、数据采集、ROS 2、真机部署、BEHAVIOR/OmniGibson/R1Pro 集成。
- 不安装 Isaac Lab，不修改 RoboHarness 现有代码；所有新增内容都在 `sim/go2_arx5/` 下。

## 已验证环境

- Isaac Sim **5.1.0.0** pip 安装：`/home/wuangda/.conda/envs/roboharness-evaluator`
- Python 3.11；无 Isaac Lab、无 ROS 2
- 无头运行需要 `OMNI_KIT_ACCEPT_EULA=YES`
- 共享服务器：使用前先看 `nvidia-smi`，只选空闲 GPU，并始终显式传 `--gpu`

## 资产

组合 URDF 来自 UMI-on-Legs（MIT），已固定 commit 和哈希：

- 仓库：`real-stanford/umi-on-legs` @ `d75c9c182d8044dadf53043612da2ffbf1936a97`
- 文件：`mani-centric-wbc/resources/robots/go2_arx5/go2_arx5_finray_x85_z94.urdf`
- 45,671 bytes；SHA-256 `b20734782101b7bbd1bd1a1b7dc4bd5dcf61abc982a65f37eabc2f49b51babf2`
- 41 links / 40 joints / **18 revolute**（Go2 12 腿关节 + ARX5 6 臂关节）
- 安装关节 `trunk_arm_joint`：`base` → `base_arm_link`，`xyz = 0.085 0 0.094`
- finray 夹爪为固定结构，无独立手爪自由度

网上下载的 URDF/网格和生成的 USD 不入库；`assets.lock.json` 记录 commit、哈希和结构校验值。

## 快速开始

```bash
cd /home/wuangda/RoboHarness/sim/go2_arx5

# 1) 资产 + CPU 校验（无 GPU）
bash scripts/fetch_assets.sh
python3 scripts/prepare_assets.py
python3 -m unittest discover -s tests -v

# 2) 选一张空闲 GPU
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv

# 3) URDF -> USD（一次；约 15 秒）
export OMNI_KIT_ACCEPT_EULA=YES
/home/wuangda/.conda/envs/roboharness-evaluator/bin/python scripts/convert_urdf.py --gpu 0

# 4) 渲染（每张约 15 秒）
/home/wuangda/.conda/envs/roboharness-evaluator/bin/python app.py \
  --gpu 0 --pose neutral_stand --camera iso \
  --screenshot output/neutral_iso.png --report output/neutral_iso.json

/home/wuangda/.conda/envs/roboharness-evaluator/bin/python app.py \
  --gpu 0 --pose arm_raised --camera iso_tall \
  --screenshot output/arm_raised_iso_tall.png --report output/arm_raised_iso_tall.json

# 5) 端到端冒烟（转换 + 两张渲染 + 断言）
/home/wuangda/.conda/envs/roboharness-evaluator/bin/python tests/smoke_headless.py --gpu 0
```

`--gpu` 是 `nvidia-smi` 的物理索引；脚本会在启动 Kit 前检查显存和该卡上的计算进程，并用 `CUDA_VISIBLE_DEVICES` + `multi_gpu=False` 限制到单卡。

## 姿态与相机

- `configs/poses.json`：`neutral_stand`（四足站立、臂归零）和 `arm_raised`（臂抬起）。
- `configs/scene.json`：地面、灯光、机器人底座高度 `base_z`、五个相机预设（`iso` / `iso_tall` / `front` / `side` / `arm`）。
- 姿态值会由 CPU 测试对照 URDF 限位检查；新增姿态时保持 18 个关节齐全。

## GUI（可选）

当前服务器没有 `DISPLAY`。可以用现有的 xpra 环境：

```bash
/home/wuangda/.conda/envs/roboharness-xpra/bin/xpra start :100 \
  --bind-tcp=127.0.0.1:14500 --html=on --daemon=yes

# 本地：ssh -N -L 14500:127.0.0.1:14500 <user>@<server>
# 浏览器打开 http://127.0.0.1:14500

DISPLAY=:100 OMNI_KIT_ACCEPT_EULA=YES \
  /home/wuangda/.conda/envs/roboharness-evaluator/bin/python app.py --gui --gpu 0 --pose neutral_stand
```

GUI 为 best-effort；无头截图是主要验证路径。

## 文件

```
app.py                     场景、姿态、相机、截图、GUI
scripts/fetch_assets.sh    稀疏 git 拉取固定 commit 的 URDF/网格
scripts/prepare_assets.py  只复制被引用的 16 个网格并生成 lock
scripts/convert_urdf.py    Isaac Sim 5.1 URDF -> USD 转换与结构报告
tests/test_assets.py       CPU-only 哈希/结构/安装偏置/姿态限位
tests/smoke_headless.py    GPU 端到端冒烟
configs/                   import / scene / poses 配置
generated/                 生成的 USD 与配置层（gitignored）
assets/                    下载与 staged 资产（gitignored）
output/                    PNG/JSON 输出（gitignored）
```

## 已知限制

- 底座默认固定（`fix_base=true`），只做可视化；没有步态或运动控制器。需要浮空底座时改 `configs/import.json` 的 `fix_base` 并加 `--force` 重转。
- finray 夹爪在 URDF 中是固定结构，不提供手指开合。
- 保留 Go2/ARX5 资产自带的 DAE/STL 材质；颜色偏白、有贴图差异是上游资产本身的材质，不是渲染错误。
- 无头截图使用实时渲染，画面有轻微噪声；需要更干净的图可多次渲染或调高渲染采样。
- 上游 URDF 对 ARX5 的质量/惯量做过重标定（见 UMI-on-Legs 论文）；本平台直接复用其组合 URDF。

## 排障

- **EULA 报错**：确保 `export OMNI_KIT_ACCEPT_EULA=YES`。
- **找不到 USD**：先运行 `scripts/convert_urdf.py`；检查 `generated/go2_arx5_robot.usd` 和 `generated/configuration/` 是否都在。
- **GPU 被占用**：脚本会拒绝启动；换一张空闲卡，不要 kill 其他用户进程。
- **`CUDA_VISIBLE_DEVICES` 冲突**：如果 shell 已设置该变量，请 `unset CUDA_VISIBLE_DEVICES` 或只保留所选物理卡；脚本会拒绝与 `--gpu` 不一致的映射。
- **截图全黑/全灰**：程序会自动重试；若仍失败，确认 `generated/configuration/` 完整，并查看 `generated/convert_report.json` 的 `unresolved_meshes`。
- **网格路径问题**：`prepare_assets.py` 会保持 `resources/robots/...` 相对布局；转换报告应显示 `unresolved=0`。

## 授权

见 `THIRD_PARTY_NOTICES.md`。下载的资产和生成的 USD 不随仓库分发。

## Go2＋ARX5 的 RoboHarness V1 zero-shot 评估

[整机 URDF](assets/robot/go2_arx5_wbc.urdf) 包含 Go2 的 12 个腿关节、ARX5 的
6 个臂关节、耦合的两指滑轨和工具末端。头部与腕部相机的固定光学坐标系分别
挂在 `base` 与 `link6` 上。保留的视觉和碰撞网格通过同目录的 `resources/`
解析。MuJoCo 用这份 URDF 编译整机，光学坐标系在编译时成为两个机载相机。
[RoboHarness 原始 V1 Claude Code harness](https://github.com/BinceQu/RoboHarness/blob/main/harness/v1/claude_code/README.md)

入口从官方提交 `a0936867` 提取 V1 launcher、MCP 和插件，在独立会话中
用 `qwen3.8-flash` 运行 `--task`。Go2 仿真通过本地 BEHAVIOR REST 接口发布工具。
工具调用、点选像素、`image_id`、底盘位移、抓取计划和抬升量由模型填写。
官方 V1 将头部图像和工具结果交给模型，再把模型选择的像素换成接口坐标。
腕部图像可用于观察抓取。正式任务提示只描述目标，图像由模型自己调用相机获取。

在 RoboHarness 根目录运行。第一次需要安装官方 V1 插件环境，模型连接读取
已有的 `.local/model.env`。可以用 `--v1-python` 指定已安装官方 V1 依赖的
Python，用 `--claude-bin` 指定 Claude Code。

```bash
./sim/go2_arx5/run_roboharness_wbc.sh --setup-v1
./sim/go2_arx5/run_roboharness_wbc.sh --probe
./sim/go2_arx5/run_roboharness_wbc.sh \
  --task "Pick up the object on the floor and hold it above the ground."
```

`claude_stream.jsonl` 保存官方 CLI 事件，`trajectory/` 保存 V1 工具轨迹，
`tool_calls.json` 保存仿真实际接收的调用，`ground_pick.mp4` 回放实际物理状态。
`outcome.json` 分别记录 Qwen 模型工具调用和物理抓取结果。抓取验收要求
物体底部离地至少 10 cm、双指接触和四脚承重保持 1 秒。当前场景是 80 g
圆柱，抓取计算使用 42 mm 的物体几何；这是单场景的 zero-shot 任务入口。

位于 `output/roboharness_wbc/verified_2026-12-04` 的旧回放是本地工具链测试。

## Isaac Sim 5.1 拾取与搬运

[搬运房间 USD](assets/transport_room.usda) 使用米制和 Z 轴朝上。Go2 从房间一端出发，
距绿色地面圆柱约 2.4 m；蓝色托盘与取物点相距约 1.8 m。房间带地面、墙体、
工作台和储物柜碰撞。PhysX 负责浮动底盘、手指、圆柱和托盘的动力学。头部与腕部
RGB-D 使用整机 URDF 的最新标定。沿用现有 SuperMimic checkpoint、训练时的
观察组织、动作时延和关节 PD 参数。
[Isaac Sim URDF 导入](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/importer_exporter/import_urdf.html)
[Isaac Sim RGB-D 相机](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/py/source/extensions/isaacsim.sensors.camera/docs/index.html)

工具沿用官方 V1 launcher、MCP 和 BEHAVIOR REST 拓扑。模型从头部相机选取当前像素，
决定何时靠近、抓取、收臂、搬运和释放。持物可以通过
`set_arm_to_grasp_position(gripper="keep")` 或 `reset_body` 收到行走姿态。
`plan_place_pose` 用托盘内部像素的深度生成放置位姿，`exec_plan_pose` 执行。
夹爪放开并撤离后，系统按物体边界、速度与双指接触检查物体是否在托盘内稳定落地。
[RoboHarness V1](https://github.com/BinceQu/RoboHarness/blob/main/harness/v1/claude_code/README.md)

在 RoboHarness 根目录执行。可选的 `--prepare-isaac` 在没有 GPU 时也能检查网格路径
并输出房间 USD 与供导入的 URDF。冒烟检查启动真实 Isaac Sim，检查站稳、两路 RGB-D
和 20 cm 前移。正式评估使用 `--backend isaac`，可加 `--gui` 打开 Isaac Sim 窗口。

```bash
./sim/go2_arx5/run_roboharness_wbc.sh --prepare-isaac

export OMNI_KIT_ACCEPT_EULA=YES
./sim/go2_arx5/run_roboharness_wbc.sh --smoke-isaac --gpu 0
./sim/go2_arx5/run_roboharness_wbc.sh --backend isaac --gpu 0
```

正式运行默认打开本地实时页面 `http://127.0.0.1:8798/`。每次运行的目录会输出到终端，
其中包括 `transport_scene.usda`、`transport.mp4`、相机图与深度、
`isaac.log`、官方 V1 轨迹以及 `outcome.json`。验收逐项记录起点远距观察、
实际靠近距离、抬升与收臂、带物移动距离及最低离地高度、释放后稳定落在托盘内。
带物段和靠近段分别需要实际位移至少 1 m。零样本通过还要求官方轨迹记录到 Qwen
工具调用。可用 `--actor` 指定 checkpoint 或 `--isaac-python` 指定 Isaac Sim Python。
