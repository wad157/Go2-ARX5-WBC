# Go2＋ARX5 底盘与夹爪联合训练

## 已完成的底盘基线

采用 `2026-11-29_14-24-58` 这一轮作为机械臂训练前的固定臂基线。离线
W&B 日志记录了 4,001 次日志更新和退出码 0，对应每 10 步记录一次的
40,001 步训练。按 256 个并行环境计算，共采集 10,240,256 条仿真样本。

- [策略权重](../../../logs/Go2ARX5-FixedArm-Locomotion/2026-11-29_14-24-58/actor.pt)
- [世界模型](../../../logs/Go2ARX5-FixedArm-Locomotion/2026-11-29_14-24-58/world_model.pt)
- [价值网络](../../../logs/Go2ARX5-FixedArm-Locomotion/2026-11-29_14-24-58/critic.pt)
- [64 回合评估明细](../../../logs/Go2ARX5-FixedArm-Locomotion/2026-11-29_14-24-58/eval-velocity-0.5m.json)
- [0.5 m、15° 和站立的演示视频](../../../logs/Go2ARX5-FixedArm-Locomotion/2026-11-29_14-24-58/videos/all-cases.mp4)

`actor.pt` SHA-256 为 `90f65ee6c27b69b9248c54eb37e3914e4fb73bbd15302a8530e913e3b210fa7c`。

| 工况 | 达标 | 步态与误差 |
| --- | ---: | --- |
| 站立 | 2/2 | 最大漂移 1.03 cm |
| 前进 0.5 m | 5/5 | 平均终点误差 2.93 cm，对角交替 5/5 |
| 后退 0.5 m | 5/5 | 平均终点误差 3.00 cm，对角交替与右前脚离地均为 5/5 |
| 左移 0.5 m | 5/5 | 平均终点误差 2.87 cm，对角交替 5/5 |
| 右移 0.5 m | 5/5 | 平均终点误差 3.47 cm，对角交替 0/5 |
| 左转 15°–180° | 21/21 | 平均角度误差 3.14°，最大漂移 3.62 cm，对角交替 16/21 |
| 右转 15°–180° | 21/21 | 平均角度误差 3.90°，最大漂移 6.04 cm，对角交替 0/21 |

64 回合均无跌倒。左右 180° 各通过 4/4，平均实际转角分别为 +176.86°
和 −176.08°。平移基线的实测距离为 0.5 m。6 m、10 m 属于完整评估的待测工况。
右移和右转已通过到点判据，步态交替仍由单独指标跟踪。下列命令用当前的
到点反馈复测该权重。历史结果见归档的评估文件。

```bash
./train_go2_arx5.sh --device cpu --num-envs 64 --seed 42 --eval-suite locomotion --eval-distances-m 0.5 \
  --evaluate logs/Go2ARX5-FixedArm-Locomotion/2026-11-29_14-24-58/actor.pt
```

## 底盘任务

当前训练沿用官方 SuperMimic 的共享世界模型、回放和 BPTT actor–critic。
组合 URDF 保留机械臂质量和惯量。空载底盘回合由原有 PD 控制器保持六个臂关节的
收臂目标。策略输出 18 维动作，持物行走可在收臂目标附近做小幅调整。
腿部位置目标在进入 20 ms 延迟前按各关节的 URDF 限位约束。仿真、回放
和想象 rollout 使用同一组限幅后的动作。
训练采集时，12 个腿部动作加入归一化标准差 0.10 的高斯噪声，再统一限幅。
每回合约四分之一的环境还会尝试按摆动相位协调弯腿。同一对角组在一次摆动内
共用一个随机幅度，足底目标的三角形曲线决定扰动何时增减。小腿位置目标的
峰值偏移从 0.45–0.55 rad 抽取，大腿按相反方向取 0.55 倍。
这些环境还沿当前平移指令尝试平滑的足端水平偏移。偏移通过默认站姿的足端
雅可比换算为关节扰动，幅度每回合随机抽取，快进时降低幅度。
按摆动相位协调扰动参考了 [RoboDuet 步态时钟](https://github.com/locomanip-duet/RoboDuet/blob/master/go1_gym/envs/automatic/legged_robot.py#L1768-L1809)
以及 [Lattice](https://arxiv.org/abs/2305.20065) 中跨时间和关节相关的探索思路。
回放记录延迟后实际执行的动作。想象轨迹和评估使用确定性动作。

策略接收前后速度、横移速度和偏航角速度。单轴采样中 80% 的指令用于平移，
原地左转和右转各占 10%。前后速度幅值为 0.15–0.35 m/s，横向为
0.12–0.28 m/s，转向为 0.30–0.65 rad/s。约 5% 的底盘回合练习站立，训练回合
覆盖 0.55–2 秒的短指令、3–8 秒的常规指令和 8–20 秒的持续行走。
课程展开后，约 35% 的非站立底盘回合训练独立采样的平移与转向组合，
其中部分在回合中平滑换向。少量单轴平移回合延长到 25–65 秒。
动作指令首尾有 0.50 秒速度斜坡，部分平移指令带小幅横向修正。
速度指令和站立采样参考 [宇树的速度任务配置](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/src/tasks/velocity/velocity_env_cfg.py#L202-L219)。

评估的上层控制根据起始位姿、实际位姿和目标计算速度参考。平移时纠正横偏，
同时将测得航向与起始航向的最短角差变成偏航速度指令。该修正的死区为 1.5°，
限幅为 0.30 rad/s，有明确转向的指令优先。纯平移训练与想象 rollout 同样更新航向。
转向时累计有符号偏航，并按相对起点的二维偏移施加有限回中速度。训练使用有界的转向漂移代价。
接近目标时减速。策略输入和训练使用相同的速度特征。
每回合按目标量和速度上限分配时间，再留 0.5 秒观察停稳。到点减速和停稳
检查参考 [Nav2 控制器](https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/controller_plugins/configuring_regulated_pp/#approach_velocity_scaling_dist)
和 [Nav2 停稳判定](https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/core_servers/controller_server/controller_server_plugins/stopped_goal_checker/)。

转步采集在每只脚的标称位置上按偏航角速度计算切向扰动，并用回合起点的
位置误差限制探索造成的平移。该修正只用于仿真采集，评估由策略直接输出动作。
步态激活参考 [Unitree Go2](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/src/tasks/velocity/mdp/observations.py#L48-L58)，
转向时前后脚的扰动方向参考 [RoboDuet 落脚公式](https://github.com/locomanip-duet/RoboDuet/blob/master/go1_gym/envs/rewards/rewards.py#L223-L251)。

奖励采用 [Unitree Go2 平地任务](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/src/tasks/velocity/config/go2/env_cfgs.py)
的速度跟踪（各 +1）、机身倾斜（−1）、腿姿态（+1）、实际腿关节软限位
（−10）、动作变化（−0.05）和滑脚（−0.25）。
抬脚按 [RoboDuet 的摆动相位和净空公式](https://github.com/locomanip-duet/RoboDuet/blob/master/go1_gym/envs/rewards/rewards.py#L186-L191)
计分。对角两组腿交替摆动，足底目标在摆动中段达到 4 cm。权重为 −30，
摆动期脚贴地也会产生高度误差。两个对角组的相位直接用设备上的张量计算，
适用于 SuperMimic 策略更新的 CUDA Graph 捕获。
腿姿态以本机默认关节角为中心，采用官方 Go2 的步行偏差尺度
0.15 / 0.35 / 0.50 rad，分别用于髋关节、大腿和小腿。线速度奖励的误差尺度
保留 0.25 m/s 以匹配低速指令。动作变化使用限幅后的归一化动作一阶差分。
行走滑脚沿用 12 月 1 日的公式。仿真和想象轨迹都用足底高度近似接触，
对接触脚的世界坐标水平速度平方求和。站立位移单独计分。

组合负载与固定指令方式参考 [UMI-on-Legs 固定臂配置](https://github.com/real-stanford/umi-on-legs/blob/main/mani-centric-wbc/config/env/combo_go2ARX5_fixed_locomotion6d.yaml)。
固定臂先学走路的阶段顺序参考 [RoboDuet](https://github.com/locomanip-duet/RoboDuet/blob/master/scripts/auto_train.py)
和 [ODYSSEY](https://arxiv.org/html/2508.08240v1#S3.SS2)。

## 从 12 月 1 日全身策略微调负载适应

从 `2026-12-01_01-46-49/actor.pt` 初始化同一个 18 维 SuperMimic actor。
先用同目录的世界模型和 critic 初始化，补零扩展腕部质量输入。
前 4,096 个采集步用于世界模型热身，actor 学习率为 `1e-5`。
默认训练 20,001 个采集步，256 个环境共采集 5,120,256 条样本。
速度任务和位姿任务仍按 70% / 30% 混合，从一开始覆盖原有组合移动、
全方向、近地和收回位姿。停留奖励采用 12 月 1 日最终的 0.055 m 和 0.14 rad
宽度，训练期间保持该精度档位。历史两轮的源码和命令见
[11 月 30 日与 12 月 1 日训练复现](../../../docs/reproducibility/go2-arx5/README.md)。

每次重置有一半概率空载，有一半概率从腕部负载范围采样。前 40% 训练进度中，
负载范围从 20–80 g 扩展到 20–200 g。载荷和任务独立抽样，因此移动和操作
都覆盖空载和带载。腕部连杆质量和惯量随额外质量变化。世界模型和 critic 接收
实际质量，actor 通过机器人状态和速度或位姿指令做出动作。

带载轨迹用原任务回报学习，空载轨迹用动作误差保持原策略。冻结 actor 的编码、
归一化和隐藏层，只更新最后一层。对相同观测的每个关节动作，相对原策略的目标
角修正上界为 0.025 rad。最终 actor 沿用原 checkpoint 格式。
RoboHarness 负责候选抓取位姿、开合宽度、收臂和物理夹持监测。
圆柱仍可用于既有抗扰回归评估。

训练关闭推扰和底盘质心偏移。MuJoCo 训练、评估与 RoboHarness 的 MuJoCo 场景
共用 `timestep=0.005`、`decimation=4`、`cone="pyramidal"`、`impratio=1`，
足底滑动摩擦范围为 0.95–1.05。
[Unitree Go2 配置](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/src/tasks/velocity/velocity_env_cfg.py)
· [MuJoCo 接触](https://mujoco.readthedocs.io/en/stable/modeling.html#slow-slippage)
· [RoboDuet 两阶段训练](https://locomanip-duet.github.io/RoboDuet.pdf#page=3)
· [ODYSSEY 全身控制与载荷](https://arxiv.org/html/2508.08240v1#S3.SS2)

在 SuperMimic 仓库根目录执行。

```bash
TORCHDYNAMO_DISABLE=1 ./train_go2_arx5.sh --device cuda:0 --num-envs 256 --seed 42 \
  --stage whole-body --steps 20001 \
  --init-wbc-actor logs/Go2ARX5-FixedArm-Locomotion/2026-12-01_01-46-49/actor.pt
```

验收包含站立、两档速度、前后左右、双向转动到 180°、6/10 m 航向保持，
以及常规、站姿和近地位姿。空载和额外 150 g 两组使用同样的命令。

```bash
actor='logs/Go2ARX5-FixedArm-Locomotion/<本轮微调目录>/actor.pt'
./train_go2_arx5.sh --eval-suite all --evaluate "$actor"
./train_go2_arx5.sh --eval-suite all --eval-wrist-load-kg 0.15 --evaluate "$actor"
```

日志和权重保存在 `logs/Go2ARX5-FixedArm-Locomotion/<时间>/`。
小规模训练可加 `--smoke`，只检查仿真可用 `--check-physics`。
`--eval-suite robustness` 是显式运行的旧版持物与推扰回归套件。

## 夹爪目标位姿

外部命令传一个固定任务坐标系下的夹爪位姿，顺序为 `x y z qw qx qy qz`，
位置单位为米。在 MuJoCo 中，任务系原点是该并行环境的地面原点，轴向与仿真世界
一致。任务每次接到命令，从当时测得的夹爪位姿平滑过渡到目标。位置沿直线变化，
朝向沿四元数最短旋转变化，起止速度平滑。持续执行时保持该目标，直到收到新命令。
高层可以用每次发送的同一个接口驱动到点，机身高度和俯仰由策略控制。

```python
task = env.unwrapped.command_manager.get_term("command")
task.set_gripper_pose([0.46, 0.0, 0.75, 0.528, -0.470, 0.470, -0.528])
obs = env.get_observations()
```

以上调用用于环境已重置后。单点仿真验收通过同一入口，并在停留 0.5 秒后结束。

```bash
./train_go2_arx5.sh --device cuda:0 --num-envs 1 \
  --evaluate 'logs/Go2ARX5-FixedArm-Locomotion/<时间>/actor.pt' \
  --target-pose 0.46 0 0.75 0.528 -0.470 0.470 -0.528
```

同一个 actor 按回合混合学习 70% 底盘速度指令和 30% 夹爪目标位姿。
训练、想象 rollout 和外部单点调用使用同一位姿参考。策略预看现在至未来
0.9 秒的末端位置与朝向。机身高度和俯仰的训练参考从标定的目标支持姿态取值，
用于奖励和采集。外部命令只给夹爪位姿。

1. 先把夹爪回合集中在四脚站稳的降身、前俯和后仰，再逐步扩大位姿变化和
   近地目标比例。到训练中段，夹爪回合中约 25% 是姿态调整，35% 是近地，
   其余是常规和大范围位姿。用四足几何标定和机械臂正运动学生成局部采样范围，
   课程早期在标定位姿的邻域采样。课程展开后，引入工作空间中的宽范围位姿。
   约 65% 的夹爪回合在第一个目标停留 0.5 秒后，再训练收回、换侧或邻近位姿变化。
   位姿联合奖励权重为 +4。
   接近段保留较宽的奖励尺度。停留段使用实际仿真误差推进课程，位置和朝向分开升级，
   常规和近地也各自统计。在当前尺度有不少于 128 个停留帧且至少 75% 满足对应
   误差门槛和四足承重时，下一批回合才收紧该项。位置尺度从 10 cm 逐级收紧到
   1.2 cm，朝向尺度从 0.52 rad 收紧到 0.09 rad。
   [UMI-on-Legs 误差驱动的精度课程](https://arxiv.org/html/2407.10353#S9.SS6) ·
   [ODYSSEY 单网络与目标采样](https://arxiv.org/html/2508.08240v1#S3.SS2)
2. 夹爪回合新增高度、俯仰和侧倾代价，权重 −0.75。支撑代价权重 −0.90，
   约束支撑时的滑移和长时间缺脚。大范围常规位姿的初段允许小幅调脚。
   采集探索用四只脚的雅可比生成降身和俯仰扰动。站定前伸时主要靠腿部姿态调整。
   [RoboDuet 第 III 节](https://locomanip-duet.github.io/RoboDuet.pdf) ·
   [宇树 Go2 BalanceStand](https://github.com/unitreerobotics/unitree_sdk2/blob/main/example/go2/go2_sport_client.cpp)
3. 验收分别报告常规位姿、四脚姿态调整和近地位姿，并保留分项结果。
   末端停留阶段至少 90% 的帧须有四脚承重，每脚法向力至少 5 N。
   单脚累计支撑滑移不得超过 4 cm。姿态调整和近地组还检查停留时的机身
   高度与俯仰误差。新增停留段 1 cm、5° 的通过数及 P95 误差。
   连续目标的验收检查两个停留段，支撑滑移按每段分别累积。
   单点命令报告实际降身和俯仰，以末端到位、停稳和四脚承重评价结果。

### 宽范围位姿采样与验收

宽范围训练候选从连续关节分布生成，经四足支撑构型、关节限位和显式几何距离
筛查后，用末端绝对位置及相对默认腕部姿态的 XYZ 欧拉角分箱，增加稀有组合的抽样
机会。采样池每批 **8,192** 个候选位姿，课程展开后每 **8,192** 个训练步刷新。
常规和近地回合逐步加入宽范围候选，四足姿态练习仍从已标定的目标开始。

| 候选范围 | 训练 | 独立评估 |
| --- | --- | --- |
| 末端 X（m） | 0.16–0.76 | 0.12–0.83 |
| 末端 Y（m） | ±0.37 | ±0.47 |
| 末端 Z（m） | 0.06–1.04 | 0.05–1.10 |
| 相对腕部的滚转、俯仰、偏航 | ±115°、±80°、±115° | ±165°、±89°、±165° |

表中是候选筛选边界。有效组合由机器人几何决定。随机评估用独立种子逐批生成，
每个位姿到达后观察 **2 秒**。报告 3 cm／5° 和 1 cm／5° 的稳定通过数、
P95 误差、跌倒、非足部触地，以及训练位置或姿态边界外、两侧、前伸、高处和斜向
近地等分组。几何筛查针对终点构型，仿真回合另行记录触地和支撑表现。
[评估设计参考 RoboDuet 第 IV 节](https://locomanip-duet.github.io/RoboDuet.pdf#page=5)

```bash
./train_go2_arx5.sh --device cuda:0 --num-envs 256 \
  --eval-suite gripper_workspace --eval-targets 512 \
  --evaluate 'logs/Go2ARX5-FixedArm-Locomotion/<时间>/actor.pt'
```

`--eval-targets 200000` 用相同的分批方式扩大验收规模，`--num-envs` 决定每批并行数。

宇树 Go2 开源速度任务在启动环境时随机偏移 `base_link` 的三轴质心，
并用机身重力投影、角速度和关节状态驱动策略。训练奖励约束倾斜、支撑滑移等表现。
宇树另有基于模型的示例，把机身位置和姿态误差转换成期望机身加速度，
在触地与摩擦约束下求各支撑足地面反力，再计算腿关节力矩。
[Go2 训练配置](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/src/tasks/velocity/velocity_env_cfg.py#L281-L337) ·
[宇树支撑力分配示例](https://github.com/unitreerobotics/unitree_guide/blob/main/unitree_guide/src/control/BalanceCtrl.cpp#L46-L112)

### 夹爪开合

`ee_gripper` 保持为两指中间的末端参考点。SuperMimic 的 MuJoCo 模型将两侧 Fin Ray
碰撞体装到耦合的滑轨上，一个限力、限速的执行器控制开合。开合量是相对于名义闭合
位置的两指总行程，范围 0–0.08 m。真机夹宽和夹持力需按照实机标定。
腿臂 actor 权重仍使用原有的 18 个关节动作。
[UMI-on-Legs 装配说明](https://github.com/real-stanford/umi-on-legs/blob/main/real-wbc/docs/assembly.md)

```python
task.set_gripper_width(0.06)  # 张开 60 mm
measured_width_m = task.gripper_width()
task.set_gripper_width(0.0)   # 闭合
```

单点验收可在 `--target-pose` 后加 `--gripper-width-m 0.06`，输出实测行程和 2 mm
容差通过数。`--check-physics` 会先检查空夹爪全开后闭合。物体夹持和带载行走需要单独验收。
