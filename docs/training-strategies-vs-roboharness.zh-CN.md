# SuperMimic / RoboDuet / UMI-on-Legs / ODYSSEY 训练策略对比，及 Go2+ARX5 接入 RoboHarness 的底层策略分析

更新：2026-12-03。本文的“我们”部分以本地代码与日志为准：

- `src/supermimic/models.py`、`representations.py`、`learners/`、`envs/world_model_env.py`、`runners/supermimic_runner.py`
- `src/supermimic/go2_arx5/task.py`、`runner.py`、`train.py`、`robot.py`、`reach.py`、`README.md`
- `logs/` 下的训练日志与 `logs/*/eval-*.json`
- RoboHarness：`interface/behavior_interface_eval_test/tool/official_v2/tools.py`、`docs/odyssey-adaptation-plan.zh-CN.md`

外部方法以论文与官方开源实现为准，文末给出链接。

---

## 0. 结论先行

1. 四种方法解决的是同一个分层问题：**上层给目标（动作、末端轨迹、速度），低层全身控制器把它们变成 12+6 个关节的位置/力矩**。差别在于低层控制器怎么训、命令接口长什么样、是否允许“边走边操作”。
2. SuperMimic 是**模型式 RL**：先用仿真数据拟合一个可微世界模型，再让策略在世界模型里做 BPTT/actor-critic，仿真只负责产数据；RoboDuet、ODYSSEY 是在仿真里直接 PPO/RL；UMI-on-Legs 是“人类 UMI 演示训练高层扩散策略 + 仿真 RL 训练低层 WBC”的分层模仿。
3. 我们当前是**单策略、18 关节位置控制、50 Hz**：走路时收臂（机械臂动作置零），操作时四脚站定、基座保持、末端 6D 位姿跟踪；两种模式按回合互斥，约 70% 底盘 / 30% 夹爪。步态先验、支撑/滑移/基座漂移奖励分别借鉴 Unitree Go2、RoboDuet、UMI-on-Legs/ODYSSEY。
4. 固定臂走路基线已经在仿真里验收：0.5 m 四个方向 5/5，15°–180° 转向 21/21，无跌倒；联合训练（250,001 迭代、6400 万样本）已完成并有夹爪/序列/大范围视频，但仓库里没有对应的评估 JSON，**不能把视频当作验收数字**。
5. 直接接 RoboHarness：`adjust_chassis`、原地转向、短距离到点可以勉强用（要限速并加外环）；“站定伸夹爪到某个位姿”有训练基础但要先补验收；**夹爪开合、夹着物体边走边调底盘、长距离/地形、真机部署目前都不具备**。RoboDuet/UMI-on-Legs/ODYSSEY 的核心能力恰好是我们缺的那一块：边走边保持末端位姿。

---

## 1. 统一问题：低层全身控制器到底在算什么

机器人状态（18 个 actuated hinge）：

```
s_t = (p_b, R_b, q, v_b, ω_b, q̇)
p_b ∈ R^3, R_b ∈ SO(3), q ∈ R^18, v_b, ω_b ∈ R^3
```

策略输出原始动作 `a_t ∈ R^18`，执行前变成关节位置目标，再由 PD 伺服：

```
q_cmd = q_default + α ⊙ a_t            # 我们的 α = 0.25 rad
τ = Kp (q_cmd - q) - Kd q̇
```

两类最常见的低层命令：

```
速度命令：  c_t = (v_x*, v_y*, ω_z*)                        # 基座系
位姿命令：  χ_t = (p_ee*, R_ee*)                            # 任务系/世界系
```

低层策略要优化的本质是

```
max_π  E[ Σ_t γ^t ( r_track(c_t, s_t) - λ_smooth ||a_t - a_{t-1}||² - λ_limit L_joint ) ]
```

其中 `r_track` 同时包含基座速度跟踪和末端位姿跟踪；`L_joint` 是关节软限位惩罚。

**为什么“边走边拿”难**：末端在世界系的目标不动，基座在动，机械臂必须补偿基座运动。用瞬时运动学表示：

```
q̇_arm = J_arm^+ ( ẋ_ee* - J_base [v_b; ω_b] ) + (I - J_arm^+ J_arm) q̇_null
```

- `J_arm`：机械臂雅可比；`J_base`：基座运动对末端的影响。
- 第一项是“把末端速度目标减去基座贡献后再由手臂补上”，第二项是零空间姿态。
- 如果训练时机械臂动作永远被置零、基座永远站定，策略就学不到这个补偿项；一到“边走边保持末端”就会失效。这是后文判断“现在能不能用”的核心依据。

---

## 2. SuperMimic：用可微世界模型替代仿真内循环

论文：*SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*（CoRL 2026 Oral）。本地实现是它的一个任务移植。

### 2.1 训练对象

- 一个**世界模型** `f_θ`：从仿真日志的 `(s_t, a_t, sim_ctx)` 预测下一步状态增量。
- 一个**目标条件策略** `π_φ(a_t | o_t)`：在学到的世界模型里展开想象轨迹，用 BPTT + actor-critic 更新；仿真只用于采集转移和评估，策略更新不经过 MuJoCo。
- 上游默认 4096 个并行环境，任务为 G1 的动作模仿（motion tracking）+ 速度任务；动作是关节位置增量，50 Hz。

### 2.2 广义坐标表示与积分

全状态：

```
s = [ p_b(3), R_b(4), q(N), v_b(3), ω_b(3), q̇(N) ]        # 13 + 2N
```

广义坐标表示（gencoord，N=18 时为 46 维）：

```
z_t = [ z(1), g_b(3), v_b(3), ω_b(3), q(18), q̇(18) ]
z   = 根节点高度
g_b = 世界重力方向在基座系的投影
v_b, ω_b = 基座线速度、角速度（基座系）
```

网络只预测**加速度级增量**（24 维）：

```
y_t = [ Δv_b(3), Δω_b(3), Δq̇(18) ]
```

然后用半隐式积分得到下一状态（`D=4` 个仿真子步，`c=(D+1)/(2D)=0.625`）：

```
q_{t+1}   = q_t + (q̇_t + c Δq̇_t) Δt
p_{t+1}   = p_t + R_t (v_b + c Δv_b) Δt
R_{t+1}   = R_t Exp( (ω_b + c Δω_b) Δt )
```

好处：根姿态、重力投影、速度都由同一套积分推导，预测不会出现“位置和朝向各自漂移”的 kinematic 不一致；位置/朝向用解析积分，网络只学动力学残差。

### 2.3 世界模型损失

对长度为 `H=8` 的自回归 rollout，每个通道组用 Bryson 规则加权：

```
L_WM = Σ_g w_g · MSE_g,     w_g = 1 / σ_g²
```

`σ_g` 是“可接受的标称误差”：

| 通道组 | σ | 含义 |
|---|---:|---|
| root_pos | 0.01 m | 根位置 |
| root_ori | 0.02 rad | 根朝向（旋转矩阵乘 √(1/2)，使平方误差≈角度²） |
| joint_pos | 0.1 rad | 关节位置 |
| joint_vel | 3.14 rad/s | 关节速度 |

world model 是 3 层 2048 的 MLP，输入 `[rep_state, proc(action), sim_ctx]`，输出预测增量；`proc(a)=a*scale+offset`。训练数据来自回放缓冲区，`sim_ctx` 记录每个环境的域随机化参数（脚底摩擦、基座质心、编码器偏置），让同一个模型能条件化到不同物理参数。

### 2.4 策略：在想象里做 BPTT

策略输入（上游）：

```
o_t = [ rep_state, goal ]
goal = { q_{t+5k}, q̇_{t+5k} }_{k=0..9}  +  { rel_pos, rel_ori }_{anchor}
```

- 10 帧未来关节目标，帧间隔 5 个控制步（约 0.1 s），总前瞻约 0.9 s；
- `rel_pos/rel_ori`：参考动作根节点相对机器人当前根的位置/朝向（actor 端会丢掉 `rel_pos`，只保留 `rel_ori`）；
- 策略结构：每个任务一个 goal encoder → 32 维 tanh latent `z`；`z` 与当前 rep_state（或历史 proprio）拼接 → MLP(2048,1024,512,256) → 18 维动作。

优化目标：

```
J(π) = E[ Σ_{t=0}^{H-1} γ^t (Π_{k<t}(1-p_k)) r_t ]
γ = 0.99, H = 32, p_k = 软终止概率
```

- 用世界模型展开 32 步，直接对 return 反传（BPTT）；actor-critic 用 GAE(λ=0.95) 拟合 value；
- `p_k` 由参考动作与预测状态的根高度/倾角误差经过 sigmoid 得到，`survival` 连乘让“摔倒之后”的奖励不再计入；
- 没有 PPO 的 clip/ratio，也没有仿真内策略梯度；动作探索主要靠数据采集时的噪声（上游后来把采集噪声去掉了，我们的 Go2 任务又加回来了）。

世界模型环境里的奖励（上游动作模仿）：

```
r = Δt [ Σ_i w_i exp(-e_i² / σ_i²) - 0.1 ||a_t - a_{t-1}||² - 2 L_joint ]
```

跟踪项包括根位置/朝向、各 body 位置/朝向/线速度/角速度，误差尺度分别为 0.3 m、0.4 rad、0.3 m、0.4 rad、1.0 m/s、3.14 rad/s；权重 0.5/0.5/1/1/1/1。

### 2.5 数据循环与课程

- 回放缓冲区 `1000 × num_envs` 条转移；每若干环境步做一次更新：世界模型 10 个 batch × 2048 样本 × 8 步；策略 1 个 batch × 4096 样本 × 32 步。
- 重置采样：上游用 return-based RSI，把动作时间轴分箱，按“策略在该箱上回报低”提高重置概率：

```
focus = softmax(-25 · V_bin / V_max)
reset_prob = 0.5/bin_count + 0.4 · focus + 0.1 · keep
```

- 多任务：actor 有多个 goal encoder（motion、velocity），按 slot 比例分 batch，并用 latent BC 把非锚 encoder 拉向锚 encoder。

### 2.6 特点与局限

- **优点**：世界模型可微、可复用；策略更新不依赖仿真器内部，样本效率高；可以共享一个模型做多任务。
- **局限**：世界模型误差会在 32 步想象里累积；奖励是手工设计的可微代理（接触用高度 sigmoid 近似，没有真实接触力）；对训练分布外的状态（比如边走边操作、负载变化）没有保证。
- 上游是**动作模仿**：目标是参考动作窗口，不是任务奖励；它不会自己发明“抓取”这种行为。

---

## 3. RoboDuet：两个策略，一个“二重奏”

论文：*RoboDuet: Learning a Cooperative Policy for Whole-body Legged Loco-Manipulation*，RA-L 2025，arXiv 2403.17367。机器人 Go1 + ARX5（12 腿 + 6 臂）。

### 3.1 两个策略与接口

```
π_loco:  输入 26 维腿状态 + 基座 roll/pitch + c_t + 步态时钟 + 上一步 12 维腿动作
         输出 12 维腿关节位置偏移
π_arm:   输入 12 维臂状态 + χ_t(6D 末端位姿) + 基座 roll/pitch + 上一步 8 维臂动作
         输出 6 维臂关节偏移 + 2 维姿态动作 (G_p, G_r)
```

- 基座命令 `c_t = (v_x*, ω_yaw*, φ_pitch*, φ_roll*)`：前进速度、偏航角速度、俯仰、横滚；
- 机械臂的 2 维姿态动作 `(G_p, G_r)` **替换** `φ_pitch*, φ_roll*`，也就是说“手臂告诉腿：为了够到目标，机身应该俯仰/横滚多少”；
- 12 腿 + 6 臂的位置目标拼在一起下发给 PD；两个策略在同一条观测/动作链上耦合，所以叫 duet。
- 步态时钟：`t_t = [sin(2πt_FR), ...]`，四足相位由 `θ` 参数化；**当基座速度为零时把时钟置 1，四脚静止**，避免操作时抖动。

### 3.2 两阶段 PPO

- **Stage 1**：机械臂固定在 `(0, 0.8, 0.8, 0, 0, 0)`，只训 loco 策略，学会稳定 trot、速度/姿态跟踪、抗扰动；约 10,000 次迭代。
- **Stage 2**：激活 arm 策略，和 loco 同时训（也可以冻结 loco），约 35,000 次迭代；学“边走边把 6D 末端送到目标”。
- 算法是 PPO，最大化 `E[Σ γ^t r_t]`；没有集中式 critic，协作完全靠观测和动作接口。

### 3.3 奖励

```
r_loco = r_follow + r_gait + r_reg
r_gait = Σ_foot [1 - C_foot*(θ,t)] exp(-|f_foot|² / σ_cf)        # 摆动脚不受力
       + Σ_foot C_foot*(θ,t) exp(-|v_xy,foot|² / σ_cv)            # 支撑脚不滑
       + (p_xy,foot - p_xy,foot*(s))²                             # Raibert 落脚点
       + (h_z,foot - h_z,foot*)² · C_foot*(θ,t)                   # 摆动高度
r_arm  = r_manip + r_reg
r_manip = exp(-w · (Δl + Δp + Δy)) · exp(-(Δα + Δβ + Δγ))
```

`C_foot*` 是相位推导出的期望接触状态；`Δl/Δp/Δy` 是末端位置（半径/纬度/经度）误差，`Δα/Δβ/Δγ` 是朝向三轴夹角误差；`w` 平衡位置与朝向。

### 3.4 特点与局限

- **优点**：解耦好——腿和臂各自有明确的观测/动作，loco 策略可以跨四足复用（Go1/A1/Go2），臂策略单独训；显式支持 6D 末端跟踪 + 行走；步态时钟在零速时冻结，适合站定操作。
- **局限**：两阶段训练和调参成本高；机械臂只输出 6 个关节偏移 + 2 个姿态，夹爪不在动作里（抓取由上层或额外控制）；没有视觉/地图，目标由外部给。

---

## 4. UMI-on-Legs：人类演示训练高层，仿真 RL 训练低层

论文：*UMI on Legs: Making Manipulation Policies Mobile with Manipulation-Centric Whole-body Controllers*，arXiv 2407.10353。机器人 Go2 + ARX5（18 DoF）。

### 4.1 分层接口

```
高层 π_hi：输入腕部相机图像 + 本体状态，输出未来 64 步末端位姿序列（任务系）
          行为克隆（diffusion policy，DDIM，CLIP 视觉编码器），1–5 Hz
低层 π_lo：输入 18 维关节位置/速度 + 基座朝向/角速度 + 上一步动作 + 末端轨迹
          输出 18 维关节位置目标，50 Hz
```

- 低层命令不是“基座速度”，而是**任务系里的末端位姿轨迹**：

```
χ_t = (p, R_6D) ∈ R^9
trajectory = { χ_{t+k}, k = -3..3 }（每 20 ms 一个点，覆盖 ±60 ms）
           ∪ { χ_{t+1s} }（1 s 前瞻，用于提前迈步/支撑）
```

- 任务系跟踪是关键：目标固定在世界/任务里，基座动的时候腿和臂一起把末端“钉”在目标上；这让低层可以主动用腿抵消基座扰动。
- 训练数据：高层用真实 UMI 手持夹爪演示（500 条 tossing、25 条 pushing、1400 条 cup rearrangement 的公开 checkpoint）；低层**不需要任务仿真**，只是在仿真里学“跟踪任意末端轨迹”。

### 4.2 低层 WBC 训练

- 仿真 RL（PPO 类），动作是 18 个关节位置目标；观测是 18 q/q̇ + 基座姿态/角速度 + 上一步动作 + 末端轨迹；50 Hz 策略、200 Hz PD。
- 主奖励把位置和朝向**耦合在一个指数里**：

```
r_pose = exp( -( ε_pos/σ_pos + ε_orn/σ_orn ) )
```

  作者说分开写会导致只精于位置或只精于朝向；课程逐步收紧 `σ`，先探索后精确。
- 其他奖励：pose reaching +4、关节限位 −10、关节加速度 −2.5e-7、关节力矩 −1e-4、根高度 −1、碰撞 −1、action rate −0.01、机身-末端对齐 −1、足力均衡 −1、脚下位于髋下 −1。
- 域随机化：推力、关节摩擦/阻尼、接触摩擦、机身/臂质量与质心、20 ms 控制延迟、每 20 s 随机传送（模拟里程计漂移）；后期再加动作率/力矩/姿态的安全微调。
- 没有“先固定臂再全身”的两阶段；高层和低层完全分开训。

### 4.3 特点与局限

- **优点**：最接近“人类演示 → 移动操作”的范式；高层只需 wrist 相机，低层任务无关；任务系跟踪天然支持“边走边保持末端”；对动态任务（抛、推）也能用。
- **局限**：需要高质量的 UMI 演示；高层是扩散策略，推理 1–5 Hz，需要外部 GPU（论文里 4090）；低层仍然没有夹爪动作（夹爪由 UMI 策略/上层控制）；感知只有腕部相机，长距离导航要靠外部。

---

## 5. ODYSSEY：单网络全身策略 + 高层 VLM/感知/导航

论文：*ODYSSEY: Open-World Quadrupeds Exploration and Manipulation for Long-Horizon Tasks*，arXiv 2508.08240。机器人四足 + 6 DoF 臂。

### 5.1 系统分层

```
高层：VLM/LLM 任务规划（navigate / pick / place / push / pull / drag + 粗航点）
感知：LiDAR SLAM、实例图（RAM++ / GroundingDINO / MobileSAM 类）
低层：一个 RL 全身策略，同时接收底盘速度 + 末端 6D 目标
```

RoboHarness 适配的是高层的感知、实例图、任务计划与地图导航；**低层 WBC 仍是论文自己的策略**，RoboHarness 没有把它搬到 R1Pro 之外。

### 5.2 单网络 WBC

```
输入 o_t = [ c_t(3), e_t(6), s_t(36), g_t(3), m_t, a_{t-1} ]
c_t = (x̂, ŷ, ω̂)          基座系速度命令
e_t = 6D 末端目标          基座系
s_t = 18 关节位置 + 18 关节速度
g_t = 重力方向
m_t = 局部高度图
输出 a_t ∈ R^18
q_cmd = q_default + a_t
```

- 一个网络、18 维动作，50 Hz 策略、200 Hz PD；底盘速度和末端目标**同时**输入，所以天然支持边走边操作。
- 训练：RL，两阶段课程；**前 2,000 次迭代固定臂**（只学走路 + 静态负载），之后放开全部 18 关节，加入末端位置/朝向跟踪和臂的力矩/加速度/功率惩罚。
- 步态奖励用“对角同步、异对异步”的乘积形式：

```
r_gait = Π_sync r_s(i,j) · Π_async r_a(k,l)
r_f(leg) = exp(-0.5 (f(leg) - f_target)²)
```

- 末端目标采样：以臂基座为中心的球体积内采样，**高度在世界系固定**，再转换到运动中的基座系；这样目标不会随基座俯仰/地形高度漂移。
- 域随机化：摩擦、机身/末端质量、执行器增益、关节/基座重置、推力、初始速度/姿态；末端质量随机化用来模拟未知负载。

### 5.3 特点与局限

- **优点**：单网络、接口最简单（速度 + 末端位姿），和 RoboHarness 这类“底盘工具 + 末端工具”的接口最匹配；支持行走 + 操作 + 高度图。
- **局限**：高层需要 LiDAR/视觉/规划一整套；低层训练细节（网络结构、PPO 超参）论文未完全展开；夹爪仍不在 18 维动作里（由上层夹爪控制）；目标采样和课程是任务相关的工程。

---

## 6. 四种方法对比

| 维度 | SuperMimic | RoboDuet | UMI-on-Legs | ODYSSEY |
|---|---|---|---|---|
| 机器人 | G1 人形（上游）；我们移植到 Go2+ARX5 | Go1/A1/Go2 + ARX5 | Go2 + ARX5 | 四足 + 6 DoF 臂 |
| 低层学习范式 | 可微世界模型 + BPTT/actor-critic | 仿真 PPO，两个策略 | 仿真 RL（PPO 类） | 仿真 RL，单网络 |
| 训练信号 | 参考动作跟踪（上游）；我们改成任务奖励 | 速度 + 步态 + 6D 末端 | 任意末端轨迹跟踪 | 速度 + 末端 + 步态 + 高度图 |
| 低层命令接口 | 未来 10 帧关节目标 + 根相对位姿 | 速度/姿态 + 6D 末端，臂输出 2 维姿态给腿 | 任务系末端轨迹（±60 ms + 1 s） | 基座速度 + 6D 末端（基座系） |
| 动作空间 | 关节位置增量（N） | 12 腿 + 6 臂 + 2 姿态 | 18 关节位置 | 18 关节位置偏移 |
| 控制频率 | 50 Hz | 50 Hz | 50 Hz（高层 1–5 Hz） | 50 Hz（PD 200 Hz） |
| 是否支持边走边操作 | 上游是动作模仿；我们的任务目前**不支持** | **支持** | **支持** | **支持** |
| 夹爪 | 不在动作里 | 不在动作里 | 不在动作里 | 不在动作里 |
| 感知 | 无（本体状态） | 无（外部给目标） | 腕部相机（高层） | LiDAR + 视觉 + 地图 |
| 部署 | 仿真；上游可 ONNX | 真机 | 真机（Go2+ARX5） | 真机 |
| 关键公式 | `L=Σ w_g MSE_g`, `J=E[Σγ^t r]` | `r_manip=e^{-wΔlpy}e^{-Δαβγ}` | `r=exp(-(εp/σp+εo/σo))` | `r_gait=Πsync·Πasync` |

**本质区别**（不是“谁更好”，而是三个设计轴）：

1. **监督对象不同**：SuperMimic 学“像参考动作”；RoboDuet/ODYSSEY 学“跟踪外部命令”；UMI-on-Legs 学“跟踪末端轨迹”。前者的奖励来自动作数据，后两者来自任务命令。
2. **训练信号来源不同**：SuperMimic 的策略梯度来自可微世界模型；其余来自仿真器里的 RL。世界模型省仿真，但误差会累积；仿真 RL 更直接，但需要大量并行环境和域随机化。
3. **耦合方式不同**：RoboDuet 用两个策略 + 姿态接口解耦；ODYSSEY 用一个网络同时吃速度和末端；UMI-on-Legs 用“高层慢、低层快”的层级解耦。三者都支持“边走边操作”，只是解耦边界不同。

---

## 7. 我们的策略（本地 Go2+ARX5）

### 7.1 机器人与控制栈

- Unitree Go2 四足 + ARX5 6 DoF 臂，共 18 个 actuated hinge；URDF 来自 `RoboHarness/sim/go2_arx5/assets/robot/go2_arx5.urdf`。
- 位置控制：`q_cmd = q_default + 0.25 a_t`；腿 PD `Kp=40, Kd=1`，臂 PD 按关节 100/100/100/20/20/5、`Kd` 3/3/3/2/1/0.5；MuJoCo 5 ms 子步，decimation 4 → **策略 50 Hz，PD 200 Hz**。
- 动作有一拍延迟（20 ms）：`process_actions` 先下发上一步 raw action，再保存当前 action；腿动作按 URDF 限位裁剪；**非操作回合臂动作强制置零**（回到 UMI 收臂姿态）。

### 7.2 命令向量：76 维元数据，162 维 actor 特征

命令 `G_t` 是一个 76 维结构体（`GOAL_SIZE=76`），关键字段：

```
VEL(3)              目标基座系速度 [vx, vy, wz]
USE_VEL, USE_POSE_GOAL, USE_GRIPPER
TARGET, PROGRESS, CROSS_TRACK, HEADING, START_HEADING
EE_START/EE_END     夹爪起止位姿 (xyz + wxyz)
EE_BODY_TARGET      操作时的机身高度/俯仰参考
EE_FIRST_DURATION   两段夹爪目标的切换时间
EE_HOLD_WIDTH       停留精度（位置/朝向宽度）
NEXT_VEL, VEL_SWITCH_TIME, TURN_OFFSET
ELAPSED             回合内时间
```

actor 实际看到的是 `goal_features`（162 维）：

```
flags(2) + 10 × [ target_velocity(3), EE_preview(9) ] + gait_clock(2)
+ a_{t-1}(18) + a_{t-1}^{applied}(18) + 2 个零位
```

- 10 帧未来预览，帧间隔 0.1 s，约 0.9 s 前瞻；EE 预览是相对当前根系的位姿（位置 3 + 旋转 6D）；
- 加上 rep_state（46 维），actor 输入 208 维；
- `gait_clock = activity · [sin(phase), cos(phase)]`，activity 在速度 > 0.1 m/s 且 `USE_VEL` 时为 1。

**基座命令的执行方式**：

- 训练时直接给速度命令，带 0.5 s 首尾斜坡；约 5% 回合练习站立；平移 0.15–0.35 m/s、横移 0.12–0.28 m/s、转向 0.30–0.65 rad/s；短指令 0.55–2 s、常规 3–8 s、长指令 8–20 s，少量 25–65 s。
- 评估时给“位姿目标”，用同一个 `target_velocity` 把剩余误差变成有界速度：

```
along_speed = clip(2.5 · (target - progress), -cap, cap)
cross_speed = clip(2.5 · (-cross_track), -(cap - 0.8|along|), cap - 0.8|along|)
turn_yaw    = clip(2.0 · angle_error, -cap, cap)      # 原地转向死区 4°
hold_yaw    = clip(2.0 · wrap(start_yaw - yaw), -0.30, 0.30)  # 平移航向死区 1.5°
```

  转向时不用平移误差，改用“相对起点的二维漂移”做有限回中，避免原地转圈漂走。

**夹爪命令的执行方式**：

- `set_gripper_pose(xyz + wxyz)` 把任务系绝对位姿写进命令；新命令从**当前测得的夹爪位姿**出发；
- 时长 `max(distance/0.13, angle/0.7, 1.5 s)`；位置线性、朝向球面插值，进度用 min-jerk 曲线 `t³(10-15t+6t²)`；
- 可选第二段目标（收回/换侧/邻近位姿），两段之间停 0.5 s；
- 机身高度/俯仰参考从标定的“目标支撑姿态”取值，用于奖励和采集；外部命令只给夹爪位姿，机身姿态由策略自己决定。
- 独立的 `set_gripper_width(width_m)` 和 `gripper_width()` 指令与反馈用于两指总开合行程。仿真滑轨由一个限力执行器同步驱动，范围为 0–80 mm。现有 actor 的 18 个腿臂动作继续有效。

### 7.3 奖励（仿真与想象共用同一套公式）

| 项 | 权重 | 说明 |
|---|---:|---|
| track_planar_velocity | +1 | `exp(-[(vx-vx*)²+(vy-vy*)²+2(1-g)vz²]/0.25²)` |
| track_yaw_rate | +1 | `exp(-[(ωz-ωz*)²+0.05(ωx²+ωy²)]/(√0.5)²)` |
| body_orientation | −1 | 重力投影 xy 平方和（仅走路） |
| turn_drift | −0.2 | 原地转向的平面漂移 |
| joint_posture | +1 | `exp(-mean(((q-q0)/σ)²))`，走路/站立用不同 σ（0.15/0.35/0.50 vs 0.05/0.10/0.15） |
| joint_pos_limits | −10 | 软限位越界 |
| swing_clearance | −30 | 摆动脚高度跟踪 4 cm 三角波 |
| gait_contact | −0.5 | 接触概率与相位期望的平方差 |
| foot_slip | −0.25 | 支撑脚水平速度 |
| action_rate | −0.05 | 相邻动作平方差 |
| track_gripper | +4 | `0.25·coarse + 0.75·detailed`，位置/朝向指数核 |
| gripper_base_drift | −0.5 | 操作时基座平移/朝向漂移 |
| gripper_support | −0.9 | 四脚支撑、滑移、缺脚 |
| gripper_posture | −0.75 | 机身高度/俯仰/横滚与目标姿态的误差 |

几个关键公式：

```
contact ≈ sigmoid((0.008 - foot_height) / 0.004)          # 可微接触代理
swing_height_target = 0.04 · (1 - |2·swing_phase - 1|)     # RoboDuet 三角波
stance_weight = ndtr(clock/κ)·ndtr((0.5-clock)/κ) + ...   # 平滑支撑权重
r_gripper = USE_GRIPPER · (0.25·coarse + 0.75·detailed)
position_width 0.14 m（移动段）→ 0.10/0.055/0.030/0.018/0.012 m（停留课程）
rotation_width 0.9 rad（移动段）→ 0.52/0.35/0.23/0.14/0.09 rad
```

- 停留精度按“常规位姿/近地位姿”两组分别统计；一组累计 ≥128 个停留帧、≥75% 满足门槛且四脚承重（每脚 ≥5 N），才升一级。
- 操作回合的验收：末端最终误差 ≤5 cm/20°，平均误差 ≤8 cm；基座漂移 ≤7 cm（大范围 +3 cm），足端漂移 ≤8 cm（+2 cm），支撑滑移 ≤4 cm，机身高度 ≤2 cm、俯仰 ≤3°，停留期 ≥90% 帧四脚承重、每脚 ≥5 N；精度档 1 cm/5°。

### 7.4 训练流程

1. **固定臂走路基线**：机械臂保持在 UMI 收臂姿态，12 个腿动作学习速度/转向；40,001 次迭代 × 256 环境 = 1,024 万样本。成果：0.5 m 四方向 5/5，15°–180° 转向 21/21，站立 2/2，无跌倒；平均终点误差 2.87–3.47 cm，站立漂移 1.03 cm。右移/右转的“对角交替”指标是 0/5，但到点判据仍通过。
2. **11 月 30 日联合训练**。用 `--init-actor` 载入 11 月 29 日固定臂 actor，初始化新增的臂输入和输出，放宽臂的归一化尺度，再训练 60,001 个采集步。
3. **12 月 1 日联合训练**。用 `--init-wbc-actor` 载入 11 月 30 日最终全身 actor，训练 250,001 个采集步，每步 256 个环境，共 64,000,256 条样本。任务混合 70% 底盘 / 30% 夹爪，课程在 15%–50% 训练进度内展开。两轮的源码和启动命令见 [历史训练复现](reproducibility/go2-arx5/README.md)。
   - 早期夹爪回合集中在四脚站稳的降身/前俯/后仰，72% 取 stance 目标；
   - 中期引入 workspace 宽范围位姿（75% 概率）、近地目标、65% 概率的第二段目标；
   - 底盘回合 35% 训练平移+转向组合，部分回合中途换向；少量 25–65 s 续航。
4. **采集探索**（只在仿真数据采集时）：
   - 所有动作加 σ=0.1 高斯噪声；
   - 25% 走路回合按摆动相位协调弯腿（小腿峰值 0.45–0.55 rad，大腿反向 0.55 倍）；
   - 按默认站姿足端雅可比，沿当前平移/转向指令加足端水平扰动（转向时加回中）；
   - 夹爪回合加机身降身/俯仰扰动和臂动作噪声；非操作回合臂噪声置零。
5. **世界模型 + actor-critic**：我们沿用 SuperMimic 的 `Dynamics`、`WorldModelLearner`、`ActorCriticPolicyLearner`；但把 WM 环境的奖励换成上面的 Go2 任务奖励（`Go2WorldModelEnv.step`），用 FK 算足端/夹爪，用高度 sigmoid 算接触，用 `failure_margin` 算软终止。actor 是单任务 `MultiEncoderAE`，`latent_bc_weight=0`，`actor_obs="rep_state"`、`history_length=1`（飞行员模式，不是部署形态）。

### 7.5 现在到底有什么

- **固定臂走路**：有正式 JSON 验收（`logs/Go2ARX5-FixedArm-Locomotion/2026-11-29_14-24-58/eval-velocity-0.5m.json`），数字如上。
- **联合训练**：有 6,400 万样本的完整 checkpoint（`logs/Go2ARX5-FixedArm-Locomotion/2026-12-01_01-46-49/`）和视频（`videos/gripper/` 部分目标、`sequence_all/` 20 个目标、`max_range/`）。2026-12-03 用该 actor 复测，6 m 和 10 m 四向平移 16/16 通过，转向 20/20 通过。空夹爪已验证全开、闭合和指定开合量。宽范围末端位姿和持物的完整验收仍待补充。
- **仿真到实机**：Go2 runner 强制 `actor_obs="rep_state"`，actor 看到的是根高度、基座线/角速度等全状态，不是部署形态的 `[projected_gravity, base_ang_vel, joint_pos_rel, joint_vel, last_action]`；`Go2Runner` 还跳过了 ONNX 导出。也就是说：**现在的 actor 是给仿真用的，不是可直接上机的观测接口**。要上机，需要状态估计（IMU + 腿式里程计）或改成 proprio 观测重训。

---

## 8. RoboHarness 工具需要什么样的底层策略

### 8.1 工具的真实语义

RoboHarness 的工具不是“直接发关节角”，而是**闭环控制器**，它反复调用低层动作接口，直到误差进入容差：

| 工具 | 它实际在做什么 | 需要的低层能力 |
|---|---|---|
| `adjust_chassis(forward, translation, spin)` | 在机器人系跟踪一段 XY 位移，然后转一定角度；带加速/减速、容差、settle、倒退恢复、深度保护 | 基座系 `(vx, vy, wz)` 速度接口 + 里程计/位姿反馈；能站住、能横移、能原地转 |
| `spin_to_facing_point` | 原地转到朝向某个点 | 偏航角速度接口 + 角度反馈 |
| `adjust_height` / `adjust_pitch` | 调整躯干高度/俯仰 | 机身高度/俯仰命令；四足站定时的姿态调整 |
| `adjust_left/right_eef_pose_in_head_frame` | 头/基座系里的末端**增量**位姿，闭环到 `pos_tol/ori_tol` | 末端 6D 位姿接口 + IK/关节控制；基座不动或慢动时的精确保持 |
| `open_gripper` / `close_gripper` | 夹爪两指 qpos/effort 控制，带力/位置判断 | 可动夹爪关节 + 接触/力反馈 |
| `move_to_reach_point` | 点击 RGB-D 点 → 底盘先到 staging 位姿 → 手臂伸到点 | 基座 XY+yaw 闭环 + 末端 reach；两者要能接力 |
| `navigate_to` / `execute_navigation` | 地图路径跟踪，持续发底盘速度 | 基座速度接口 + 外部定位/建图；低层不需要看见地图，但要能走平地和停稳 |

`adjust_chassis` 的默认上限是 `vmax=0.5 m/s`、`wmax=1.0 rad/s`；它用 `world.robot_pose()` 做闭环，速度指令是机器人系。`adjust_eef_pose` 用当前末端位姿 + 相机/头部位姿算目标，再用 IK/关节控制闭环。`open/close_gripper` 直接读两指 qpos/qvel，按 effort 或位置目标驱动。

### 8.2 一个合格的“腿+臂”低层策略至少要提供

1. **同时可用的命令通道**：基座 `(vx, vy, wz)`、末端 `(p, R)`、机身高度/俯仰、夹爪开合。关键是它们能**同时**生效，而不是互斥。
2. **任务系/世界系末端保持**：基座移动时，末端目标不动；手臂必须补偿基座运动：

```
q̇_arm = J_arm^+ ( ẋ_ee* - J_base [v_b; ω_b] ) + (I - J_arm^+ J_arm) q̇_null
```

3. **支撑与步态**：走路时四足对角支撑、摆动脚离地、支撑脚不滑；站定操作时四脚承重、机身高度/俯仰可调，CoM 投影落在支撑多边形内：

```
p_CoM,xy ∈ conv{ p_foot,i,xy }
|F_t| ≤ μ F_n                         # 支撑脚摩擦锥
```

4. **平滑的模式切换**：走路 → 停稳 → 四脚承重 → 伸臂；伸臂 → 收臂 → 起步。切换过程不能靠“策略没见过”的硬切。
5. **状态反馈**：基座位姿/速度、关节 q/q̇、末端位姿、足底接触/力；RoboHarness 的外环需要这些做闭环。
6. **负载与安全**：末端质量/惯量随机化、关节力矩限幅、跌倒检测/恢复；如果要拿东西走，必须训练“带载行走”。

### 8.3 逐工具对照：现在能不能接

| RoboHarness 工具 | 当前策略 | 判断 | 原因/条件 |
|---|---|---|---|
| `adjust_chassis` 直行/横移（短距离） | 固定臂 locomotion actor | ⚠️ 可用（仿真） | 训练速度 0.15–0.35 / 0.12–0.28 m/s；RoboHarness 默认 0.5 m/s，要限到 ≤0.35/0.28；0.5 m 有 JSON，更长距离未落盘（README 明确 6/10 m 待测） |
| `spin_to_facing_point` / 原地转 | 固定臂 locomotion actor | ⚠️ 可用（仿真） | 训练 0.30–0.65 rad/s；RoboHarness 默认 1.0 rad/s，要限到 ≤0.65；15°–180° 已验收 |
| `adjust_height` / `adjust_pitch` | 仅夹爪命令里的机身参考 | ⚠️ 部分 | 当前只在“站定操作”回合里作为 `EE_BODY_TARGET` 出现；标定姿态高度约 0.23–0.31 m、俯仰约 ±0.12 rad，workspace 采样训练到约 ±0.16 rad、评估到约 ±0.22 rad；没有独立工具接口，也不能边走边调 |
| `adjust_eef_pose_in_head_frame`（伸夹爪到点） | 联合训练 WBC actor | ⚠️ 有基础，未验收 | 仅站定、四脚承重；任务系绝对位姿，需要外环把头/基座系增量换算成任务系绝对目标；精度课程到 1 cm/5°，但仓库没有评估 JSON；工作空间训练 x 0.16–0.76、y ±0.37、z 0.06–1.04 m |
| `open_gripper` / `close_gripper` | 仿真夹宽目标和实测反馈 | ⚠️ 待适配 | 需要将现有双臂工具映射到 ARX5 单夹爪，补上接触、夹持确认和实机力矩标定 |
| `move_to_reach_point` | 基座部分可用 + 手臂部分站定 | ⚠️ 部分 | 底盘 staging 可用固定臂 actor；末端 reach 只在站定时可用；没有“走到点后连续伸手”的联合训练 |
| `navigate_to` / 长距离导航 | 联合 actor 的底盘模式 | ⚠️ 待适配 | 6/10 m 已通过平地仿真。需接 RoboHarness 的定位、路径速度和停稳反馈，地形与跌倒恢复待验证 |
| 夹着物体调底盘/转向 | 无 | ❌ 不可用 | 走路回合 `USE_GRIPPER=0`，`Go2PositionAction` 会把臂动作置零 → 手臂回到 UMI 收臂姿态；没有“载物”训练，也没有末端负载随机化 |
| 完整 pick-carry-place | 局部能力 | ❌ 待实现 | 需要抓取确认、持物姿态及载物行走 |

### 8.4 关键缺口

1. **模式互斥**：`_sample_goals` 用 `torch.where(use_gripper, gripper, locomotion)`，一个回合要么底盘、要么夹爪；即使命令里同时置 `USE_VEL` 和 `USE_GRIPPER`，训练分布里也没有这种组合。
2. **臂动作被置零**：`hold_arm_action(actions, arm_mask)` 在非操作回合把臂动作清零；这不是“保持当前末端”，而是“回到默认收臂姿态”。所以夹着东西走路时，手臂会收回去。
3. **夹稳需要反馈**：仿真已可发送开合量和读取实测宽度。工具仍需要结合夹爪电流或接触、速度和持物状态，判断到位、夹持或超时。
4. **没有负载随机化**：`sim_ctx` 只有脚底摩擦（1 维）；没有末端质量、惯量、关节摩擦、执行器延迟等 UMI-on-Legs/ODYSSEY 级别的域随机化。
5. **actor 观测不是部署形态**：`rep_state` 含根高度/基座速度，真机需要状态估计；没有 proprio 版本和 ONNX 导出。
6. **没有感知/恢复**：平地、无高度图、无视觉；跌倒即终止，没有恢复策略。

---

## 9. “现在训出来的能用吗”——分场景回答

**能用（仅仿真、仅限条件）**：

- 固定臂走路 actor：作为底盘速度执行器，做短距离 `adjust_chassis`、原地 `spin`、简单 `navigate_to`。必须把 `vmax` 限到 ≤0.35 m/s、横移 ≤0.28 m/s、`wmax` ≤0.65 rad/s；外环自己闭环到点。0.5 m/15°–180° 有验收，1–2 m 没有。
- 联合训练 WBC actor：作为“站定、四脚承重、伸夹爪到指定位姿”的低层控制器。需要先跑 `--eval-suite gripper` / `gripper_workspace` 形成验收 JSON；当前只有视频。

**不能用**：

- 真实机器人。没有状态估计、没有 ONNX/部署链路、没有实机安全层；actor 输入还是全状态。
- RoboHarness 的 `open_gripper` / `close_gripper` 工具直连。需要适配单夹爪接口与接触反馈。
- 夹着物体调底盘/转向、边走边保持末端。训练里没有这个命令组合，臂动作会被置零。
- 起伏地形和跌倒恢复。当前训练和 6/10 m 复测均在平地。
- 完整 RoboHarness 长程任务（pick → carry → place）。夹持与搬运需要连续验收。

**一个诚实的 demo 边界**：可以在仿真里做“导航到桌前 → 停稳 → 伸夹爪到目标位姿 → 保持 → 收臂 → 离开”；如果夹爪由独立控制器驱动，也可以做“站定抓取/放置”。但一旦要求“抓着物体走到另一个房间”，当前策略不成立。

---

## 10. 要做到 RoboHarness 全工具可用，需要补什么

### 10.1 推荐的目标形态

**一个统一的 WBC**：命令 = 基座速度 + 末端 6D 位姿（任务系）+ 机身高度/俯仰 + 夹爪开合；50 Hz；末端目标带 0.9–1.0 s 前瞻；走路和操作共享同一套动作，不再互斥。这接近 ODYSSEY 的单网络接口，也是改动量最小的路线；如果更看重腿/臂解耦和跨机器人复用，可以走 RoboDuet 的两策略；如果有高质量 UMI 演示，可以走 UMI-on-Legs 的分层。

### 10.2 训练任务改造

1. **命令不再互斥**：采样 `(v*, ω*, p*_ee, R*_ee, h*, θ*, gripper*)` 的联合分布；至少包含：
   - 站定 + 末端固定/变化；
   - 走路 + 末端固定（世界系）；
   - 走路 + 末端按轨迹变化（直线/圆弧/拾取-放置）；
   - 载物行走（末端保持 + 负载质量随机化）；
   - 走路 ↔ 站定的平滑切换。
2. **奖励**：基座跟踪 + 末端跟踪（建议 UMI-on-Legs 的耦合指数）+ 步态/支撑 + 机身姿态 + 平滑/限幅：

```
r = w_v · exp(-||v_b - v*||²/σ_v²)
  + w_ω · exp(-(ω_z - ω_z*)²/σ_ω²)
  + w_e · exp(-(||p_ee - p_ee*||²/σ_p² + ||log(R_ee^T R_ee*)||²/σ_R²))
  + w_gait · r_gait - w_slip · r_slip - w_lim · L_joint
  - w_ar · ||a_t - a_{t-1}||²
```

3. **课程**：站定伸臂 → 走路收臂 → 走路 + 末端固定 → 走路 + 末端轨迹 → 载物 + 扰动；末端精度课程沿用现有的 10 cm/0.52 rad → 1.2 cm/0.09 rad；负载从 0 到额定负载逐步加。
4. **域随机化**：末端质量/惯量、脚底/手部摩擦、关节阻尼、执行器延迟、基座质心、编码器偏置；把这些加进 `sim_ctx`，让世界模型条件化。现在的 `sim_ctx` 只有摩擦，至少要加末端质量和延迟。
5. **世界模型**：载物训练需要让 WM 覆盖负载、夹持约束和它们引起的腿臂动力学变化，并重新评估想象误差。单独的夹爪开合由限力位置控制器执行。
6. **感知与部署**：低层可以不看视觉，但需要：
   - 部署形态 proprio 观测（projected gravity、base ang vel、joint pos/vel、last action）+ 历史窗口；
   - 状态估计（IMU + 腿式里程计）或外部动捕；
   - ONNX/TorchScript 导出、实时推理、看门狗/跌倒保护；
   - 与 RoboHarness 的外环接口：速度、末端绝对位姿、机身姿态、夹爪 qpos/effort、状态回传。

### 10.3 最小工程路径（按优先级）

1. **补验收**：对现有 WBC actor 跑 `gripper`、`gripper_sequence`、`gripper_workspace`，落盘 JSON；先知道“站定伸臂”到底什么水平。
2. **接夹爪工具**：对接现有仿真开合控制，增加抓取检测和实机夹宽、夹持力标定。
3. **加“走路 + 末端保持”任务**：不要一上来做全轨迹；先做“基座速度 + 末端固定”的载物行走，奖励用上面的耦合指数，课程从低速直线开始。
4. **加“走路 + 末端轨迹”**：把现有 0.9 s 预览扩成 UMI-on-Legs 式 ±60 ms + 1 s 目标；先直线/圆弧，再拾取-放置。
5. **上机**：proprio 观测 + 状态估计 + 安全层 + 外环联调；先在平地做 `adjust_chassis`/`spin`，再做站定 reach，最后做载物行走。

---

## 11. 参考

- SuperMimic: *Scaling Humanoid Whole-Body Control with One Differentiable World Model*, CoRL 2026 Oral. <https://arxiv.org/abs/2610.28480>
- RoboDuet: *Learning a Cooperative Policy for Whole-body Legged Loco-Manipulation*, RA-L 2025. <https://arxiv.org/abs/2403.17367>
- UMI-on-Legs: *Making Manipulation Policies Mobile with Manipulation-Centric Whole-body Controllers*. <https://arxiv.org/abs/2407.10353>
- ODYSSEY: *Open-World Quadrupeds Exploration and Manipulation for Long-Horizon Tasks*. <https://arxiv.org/abs/2508.08240>
- Unitree Go2 速度任务与平地奖励：<https://github.com/unitreerobotics/unitree_rl_mjlab>
- RoboDuet 官方实现（步态时钟/落脚公式）：<https://github.com/locomanip-duet/RoboDuet>
- UMI-on-Legs 官方实现（Go2+ARX5 配置）：<https://github.com/real-stanford/umi-on-legs>
- 本地 RoboHarness 适配记录：`RoboHarness/docs/odyssey-adaptation-plan.zh-CN.md`
- 本地 Go2+ARX5 训练记录：`src/supermimic/go2_arx5/README.md`、`logs/Go2ARX5-*`
