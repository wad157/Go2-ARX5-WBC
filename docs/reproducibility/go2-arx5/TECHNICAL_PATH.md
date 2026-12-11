# Go2+ARX5 全身策略技术路径

本文档描述当前权重
`logs/Go2ARX5-FixedArm-Locomotion/2026-12-07_04-47-32/actor.pt`
的来源、训练策略、从 SuperMimic 的改造方式、引用的外部方法，以及它在
RoboHarness V1 中的执行链路。

---

## 1. 当前权重来源

当前权重不是从零训练，而是三段式 warm-start：

```text
SuperMimic 共享世界模型 + replay + BPTT actor–critic
        │
        ├─ 2026-11-30_14-33-36  固定臂 WBC（纯行走，从零）
        │         --init-wbc-actor
        ├─ 2026-12-01_01-46-49  whole-body + gripper + carry
        │         --init-wbc-actor
        └─ 2026-12-07_04-47-32  wrist-load fine-tune（当前）
```

核心命令：

```bash
# 12-01：从 11-30 WBC 初始化
TORCHDYNAMO_DISABLE=1 ./train_go2_arx5.sh \
  --device cuda:0 --num-envs 256 --seed 42 \
  --steps 250001 --stage whole-body \
  --init-wbc-actor logs/Go2ARX5-FixedArm-Locomotion/2026-11-30_14-33-36/actor.pt

# 12-07：从 12-01 全身策略初始化
TORCHDYNAMO_DISABLE=1 ./train_go2_arx5.sh \
  --device cuda:0 --num-envs 256 --seed 42 \
  --steps 20001 --stage whole-body \
  --init-wbc-actor logs/Go2ARX5-FixedArm-Locomotion/2026-12-01_01-46-49/actor.pt
```

时间线：

| 轮次 | 初始化 | 训练内容 | 采样规模 | 时间 |
|---|---|---|---|---|
| 2026-11-30 | 随机 | 固定臂行走 WBC | 250k steps × 256 env | ~50 min |
| 2026-12-01 | 11-30 WBC | whole-body、夹爪、carry | 250k steps × 256 env | ~5 h |
| 2026-12-07 | 12-01 全身 | wrist-load 负载微调 | 20k steps × 256 env ≈ 5.12M | ~26 min |

`2026-12-05_13-36-07` 的 800k 从零训练是对照实验，不是当前权重。它没有
warm-start，走路、抓取、carry、站立稳定性同时从零学，步态退化，因此不用于
最终策略。

---

## 2. SuperMimic 主干

SuperMimic 原有的核心是共享世界模型、replay buffer 和 BPTT actor–critic。
符号化表示：

\[
z_t = E_\phi(s_t,g_t)
\]

\[
\hat z_{t+1}=f_\psi(z_t,a_t),\qquad
\hat s_{t+1}=D_\phi(z_t)
\]

- \(s_t\)：机器人状态；
- \(g_t\)：任务目标；
- \(a_t\)：动作；
- \(E_\phi\)：表示编码器；
- \(f_\psi\)：潜在动力学；
- \(D_\phi\)：解码器。

actor 通过世界模型展开 \(H\) 步，做 BPTT：

\[
\mathcal L_\pi(\theta)
=
-\mathbb E\left[
\sum_{k=0}^{H-1}\gamma^k R_{t+k}
\right]
+\mathcal L_{\text{aux}}
\]

当前配置：

\[
H=32,\qquad \text{batch}=4096,\qquad \gamma=1.0
\]

critic 使用 GAE：

\[
\delta_t=r_t+\gamma(1-d_t)V_\omega(s_{t+1})-V_\omega(s_t)
\]

\[
A_t=\delta_t+\gamma\lambda(1-d_t)A_{t+1}
\]

\[
\mathcal L_V=\mathbb E\left[(A_t+V_\omega(s_t)-V_\omega(s_t))^2\right]
\]

训练入口仍然是 SuperMimic 的 `BpttPolicyLearner`；Go2 只替换任务、观测、
动作、奖励、鲁棒性评估和 warm-start 逻辑。

---

## 3. 从 SuperMimic 到 Go2+ARX5

代码位置：`src/supermimic/go2_arx5/`。

### 3.1 类继承关系

```text
SuperMimicRunner
  └─ Go2Runner

ActorCriticPolicyLearner
  └─ Go2PolicyLearner

WorldModelEnv
  └─ Go2WorldModelEnv

MultiEncoderAE
  └─ Go2LoadActor
```

关键文件：

- `runner.py`：`Go2Runner`、`Go2PolicyLearner`、`Go2LoadActor`；
- `task.py`：`Go2Command`、观测、奖励、动作、终止；
- `train.py`：训练入口、warm-start、评估；
- `reach.py`：夹爪可达姿态和工作空间；
- `carry.py`：负载、持物、鲁棒性；
- `curriculum.py`：课程采样。

### 3.2 观测

`full_state` 为 49 维：

\[
s_t=[p_b,q_b,q_j,v_b,\omega_b,\dot q_j]
\]

- \(p_b\in\mathbb R^3\)：机身位置；
- \(q_b\in\mathbb R^4\)：机身四元数；
- \(q_j\in\mathbb R^{18}\)：18 个关节位置；
- \(v_b\in\mathbb R^3\)；
- \(\omega_b\in\mathbb R^3\)；
- \(\dot q_j\in\mathbb R^{18}\)。

goal 为 76 维，包含速度指令、偏航速度、夹爪目标位姿、持物标志、足端/相位/
支撑信息、夹爪宽度和 hold 目标。观测组定义在 `task.py` 的 `make_env_cfg`。

### 3.3 动作

\[
a_t\in\mathbb R^{18}
\]

12 个腿部关节 + 6 个 ARX5 臂关节；夹爪开合通过
`set_gripper_width()` 单独控制。

动作到关节目标：

\[
q_t^{\text{target}}=q_{\text{default}}+0.25\,a_t
\]

关节驱动为 PD：

\[
\tau_t=K_p(q_t^{\text{target}}-q_t)-K_d\dot q_t
\]

Go2 使用 `force` drive；训练、评估和 RoboHarness 的 MuJoCo 场景共享：

```text
timestep = 0.005
decimation = 4
cone = pyramidal
impratio = 1
```

Isaac Sim 端也会把 URDF importer 生成的 `acceleration` drive 强制改成
`force`，保证与训练时 PD 力矩一致。

### 3.4 奖励

总奖励：

\[
r_t=\sum_i w_i r_i(t)
\]

主要项和权重：

| 奖励项 | 权重 |
|---|---:|
| track_planar_velocity | +1.0 |
| track_yaw_rate | +1.0 |
| body_orientation | -1.0 |
| turn_drift | -0.20 |
| joint_posture | +1.0 |
| joint_pos_limits | -10.0 |
| swing_clearance | -30.0 |
| gait_contact | -0.5 |
| foot_slip | -0.25 |
| stand_stability | -0.55 |
| action_rate | -0.05 |
| track_gripper | +4.0 |
| gripper_base_drift | -0.5 |
| gripper_support | -0.90 |
| gripper_posture | -0.75 |

速度奖励：

\[
r_{\text{vel}}
=
\exp\left(
-\frac{\|v_{xy}-v^*_{xy}\|^2}{\sigma_v^2}
\right)
+
\exp\left(
-\frac{(\omega_z-\omega^*_z)^2}{\sigma_\omega^2}
\right)
\]

其中 \(\sigma_v=0.25\) m/s，用于匹配低速指令。

RoboDuet 风格的摆动高度：

\[
h(\phi)=H_{\text{swing}}\left(1-|2\phi-1|\right)
\]

当前抬脚高度约 4 cm，对角腿交替摆动。接触脚的世界坐标水平速度平方用于
`foot_slip`；站立位移单独计分。

夹爪 6D 跟踪：

\[
r_{\text{grip}}
=
\exp\left(-\frac{\|p-p^*\|^2}{\sigma_p^2}\right)
+
\exp\left(-\frac{\theta^2}{\sigma_\theta^2}\right)
\]

`track_gripper` 权重为 +4，并配合精度课程逐步收紧。

---

## 4. 第一阶段：11-30 固定臂 WBC

目标：先让 Go2+ARX5 学会稳定行走，不要求抓取和搬运。

- 256 个并行环境；
- 约 250k 训练步；
- 固定臂、纯行走；
- 从零训练；
- 约 50 分钟；
- 输出 `2026-11-30_14-33-36/actor.pt`。

这一版的步态自然，但只解决“走”。在后来更严格的 eval 下，前进成功率约
47%，不是完整的“走+抓+搬”策略。它的价值是提供运动基座。

---

## 5. 第二阶段：12-01 whole-body + gripper + carry

命令：

```bash
TORCHDYNAMO_DISABLE=1 ./train_go2_arx5.sh \
  --device cuda:0 --num-envs 256 --seed 42 \
  --steps 250001 --stage whole-body \
  --init-wbc-actor logs/Go2ARX5-FixedArm-Locomotion/2026-11-30_14-33-36/actor.pt
```

关键点：

- 加载 11-30 的 actor；
- 加载同源的 world model 和 critic；
- 恢复 18 维动作中的手臂控制；
- 70% 速度指令 + 30% 夹爪位姿；
- 训练、想象 rollout 和评估共享同一夹爪位姿参考。

### 5.1 夹爪精度课程

初始容差较宽，满足条件后收紧：

- 位置：10 cm → 1.2 cm；
- 朝向：0.52 rad → 0.09 rad；
- 每档至少 128 个 hold 帧；
- 至少 75% 满足误差门槛；
- 末端停留要求四脚承重，每脚法向力 ≥ 5 N；
- 单脚累计支撑滑移 ≤ 4 cm。

对应实现主要在 `task.py` 的夹爪奖励、`reach.py` 的可达姿态和 workspace
采样，以及 `train.py` 的评估。

### 5.2 结果

- 约 5 小时；
- 前进/左移/右移 100%；
- 支撑脚滑移低；
- `gripper_success` 30/4；
- 最终 reward 约 203.91；
- 输出 `2026-12-01_01-46-49/actor.pt`。

12-01 是 12-07 的直接初始化来源。

---

## 6. 第三阶段：12-07 wrist-load fine-tune（当前权重）

命令：

```bash
TORCHDYNAMO_DISABLE=1 ./train_go2_arx5.sh \
  --device cuda:0 --num-envs 256 --seed 42 \
  --stage whole-body --steps 20001 \
  --init-wbc-actor logs/Go2ARX5-FixedArm-Locomotion/2026-12-01_01-46-49/actor.pt
```

运行名：`wrist-load-finetune`。

### 6.1 为什么只需 20k 步

- 20,001 采集步 × 256 env ≈ 5.12M 样本；
- 约 26 分钟；
- 不是重新学走路，而是在 12-01 的可用策略上做负载适应；
- 世界模型/critic 从 12-01 同目录加载；
- 只训练 action head 和新增的 load head。

### 6.2 冻结大部分 actor

`Go2Runner.prepare_load_finetune()`：

```python
actor.requires_grad_(False)
head.requires_grad_(True)
head.set_reference(actor.decoder[-3])
```

只更新最后一层：

\[
a=W_{\text{new}}h+b_{\text{new}}
\]

原策略：

\[
a_{\text{ref}}=W_{\text{ref}}h+b_{\text{ref}}
\]

对每个关节动作作偏差上界：

\[
\|a_{\text{new}}-a_{\text{ref}}\|\le 0.025\ \text{rad}
\]

即 `LOAD_ACTION_DEVIATION = 0.025`。

### 6.3 空载保持

空载 episode 加保持损失：

\[
\mathcal L_{\text{empty}}
=
\lambda_{\text{empty}}
\left(a_{\text{new}}(s)-a_{\text{ref}}(s)\right)^2
\]

`LoadFineTuneHead.retention_loss` 就是它。空载时 actor 被拉回 12-01 的
行为，避免负载微调破坏原有步态和抓取能力。

### 6.4 负载课程

每次 reset：

- 50% 空载；
- 50% 带载；
- 前 40% 训练进度，最大负载从 80 g 扩到 200 g：

\[
m_{\max}(p)
=
0.08+(0.20-0.08)
\cdot
\operatorname{ramp}\left(\frac{p}{0.40}\right)
\]

\[
m_t\sim U(m_{\min},m_{\max})
\]

代码：

```python
max_load = .08 + (WRIST_LOAD_MAX_KG - .08) * _ramp(progress, 0., .40)
wrist_load_fraction = .50
wrist_load_min_kg = .02
```

当前 `WRIST_LOAD_MAX_KG = 0.20`。

### 6.5 世界模型和 critic

- 从 12-01 加载 `world_model.pt` 和 `critic.pt`；
- 给腕部质量特征新增一列；
- 新列初始为零，保持旧预测不变；
- world/critic 仍接收实际质量：

\[
m_t\rightarrow\text{sim\_context}
\]

actor 不直接看质量，而是通过机器人状态、速度、位姿指令间接适应负载。

### 6.6 结果

日志关键值：

```text
Run name: wrist-load-finetune
Carry/mean_wrist_load_kg ≈ 0.056 kg
Load/active_fraction ≈ 0.51
Load/active_gripper_fraction ≈ 0.1375
Policy/actor_updates = 398
Mean reward ≈ 26.30
```

输出：

```text
logs/Go2ARX5-FixedArm-Locomotion/2026-12-07_04-47-32/actor.pt
```

这版的核心不是重新学抓取，而是在 12-01 的抓取和步态上，用很小的参数
改动适应腕部负载。

---

## 7. 为什么 12-05 从零训练会差

12-05 对照实验：

- 从随机初始化开始；
- 800k 步；
- 13.6 小时；
- carry/stand 奖励从零学；
- 没有 11-30/12-01 的步态先验。

结果：

- 能到点，0 摔倒；
- 支撑脚滑移约为 12-01 的 5–8 倍；
- 夹爪测试 `gripper_success=0`；
- 步态明显退化。

根因是从零同时学走路、抓取、搬运、站立稳定性，多目标把步态折中成了
拖脚、低抬腿的解。后来用 12-01 warm-start 的 12-07 恢复。结论是：
**warm-start 的步态先验比多训几倍步数重要**。

---

## 8. 引用的外部策略

| 来源 | 用到的部分 |
|---|---|
| SuperMimic | 共享世界模型、replay、BPTT actor–critic |
| RoboDuet | 步态时钟、摆动相位、抬脚净空、转向落脚、两阶段训练 |
| UMI-on-Legs | 固定臂组合配置、ARX5 装配、误差驱动精度课程 |
| ODYSSEY | 单网络 whole-body、目标采样、两阶段/负载训练 |
| Unitree Go2 | 速度任务、BalanceStand、腿姿态/速度跟踪 |
| Nav2 | 到点减速、停稳判定 |
| Lattice | 跨时间/关节相关的探索扰动 |
| MuJoCo | pyramidal cone、impratio、接触/摩擦一致性 |

代码中的对应：

- `task.py` 的 `swing_targets`、`gait_phase`、`gait_contact`、`swing_clearance`
  来自 RoboDuet 风格；
- `reach.py` 的精度课程和 workspace 采样对应 UMI-on-Legs / ODYSSEY；
- `training_curriculum` 的三阶段混合对应 RoboDuet/ODYSSEY 的训练顺序；
- `carry.py` 的负载、持物和鲁棒性评估对应 UMI-on-Legs / ODYSSEY 的
  load/whole-body 设置。

---

## 9. RoboHarness V1 执行链路

RoboHarness 不训练，只执行：

```text
Qwen 选像素
  → RGB-D 拟合圆柱中心
  → 标定可达姿态 + 圆柱中心 → 7D gripper pose
  → WBC actor 执行
  → 夹爪闭合 / reset_body / 搬运 / 放盘
```

### 9.1 抓取位姿

`tools.py::estimate_cylinder` 从点击像素得到圆柱中心：

- 深度 0.06–3 m；
- 颜色 chroma ≥ 22；
- 同色、同深度的连通域；
- 区域面积 18–8% 图像；
- 垂直深度跨度 ≥ 2.6 cm；
- soft-L1 拟合半径 3.5 cm 的圆；
- 残差和偏移检查。

`scene.py::low_pose` 用标定可达姿态：

\[
p_{xy}^{\text{grasp}}
=
c_{xy}+0.027\,a_{xy}
\]

\[
p^{\text{pre}}=p^{\text{grasp}}-0.105\,a
\]

- \(c_{xy}\)：圆柱中心；
- \(a\)：标定姿态的接近轴；
- 朝向来自 `GRIPPER_EVAL_TARGETS` 的 floor 姿态，再按当前 base yaw 旋转。

### 9.2 执行

```text
exec_plan_pose
  → reach_pose(pregrasp, tolerance=0.020)
  → reach_pose(pose, tolerance=0.016)
  → plan.executed = true
  → close_gripper
  → reset_body / carry
  → plan_place_pose
  → exec_plan_pose(place)
  → open_gripper
```

本次成功的关键修复：

- `reset_body` 的 10 cm 高度门槛已删除；
- `v1.py` 的 `image_url` 改为绝对本地路径，官方媒体层可加载；
- 坐标映射恢复为 0..1000 → 0..719（官方 service 会先把 720 像素转成
  0..1000 接口坐标）；
- `BEHAVIOR_IMAGE_CONVERTER` 指向可用的 ImageMagick `magick`，避免图片
  因缺少 `/usr/bin/convert` 被丢弃；
- RoboHarness 只改 Go2 集成层，没有改官方 V1 逻辑。

---

## 10. 当前验证

同一权重无视频运行：

```text
physical_pickup_verified = true
physical_task_verified  = true
verified_lift           = true
retracted_with_payload  = true
carry_displacement_m    = 1.680
maintained_payload      = true
released_and_settled_in_tray = true
min_carry_clearance_m   = 0.611
```

`zero_shot_passed=false` 只是因为 `model_tool_calls=48` 触发 max turns，
不是物理任务失败。

本次视频录制输出：

```text
/home/wuangda/RoboHarness/sim/go2_arx5/output/roboharness_wbc/v1_qwen_isaac_2026-12-09_11-24-13/transport.mp4
```

live 视图：

```text
http://127.0.0.1:8798/
```

---

## 11. 局限

- 12-07 是 wrist-load fine-tune，不是主动 carry 控制器；
- 0.08 kg 负载可抓取、抬起、短时保持；
- 0.18 kg / 0.28 kg 在正式 robustness suite 中容易掉落；
- 持续负重行走仍有局限，RoboHarness 的 1.68 m 搬运是任务级成功，不等于
  任意负载下的稳定 carry；
- GUI 的 live 页面是快照轮询，不是连续视频；smoke 视图更新受仿真 tick 和
  8-step 截图间隔限制，属于 viewer 设计问题，不是控制问题。

后续若要做真正的负载行走，应保留 12-01 的步态先验，针对自由物体和
active carry 做专项训练，而不是再从零训练。
