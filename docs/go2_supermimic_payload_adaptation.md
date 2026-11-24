# Go2 SuperMimic + 在线动力学参数辨识：完整流程与实验记录

## 1. 先用一句话说明这套方案

这套方案把“突然增加 5 kg 后仍要保持速度跟踪”看成一个部分可观测控制问题：机器人不能直接读取当前载荷，只能从最近约 0.4 s 的本体运动历史中推断附加载荷，再把推断结果交给条件化策略。SuperMimic 的可微世界模型负责在训练期提供可反向传播的动力学一致性约束和想象轨迹；部署时不运行世界模型，也不在线更新网络权重，只用固定的 GRU、MoE actor 和 PD 控制器组成 20 ms 的前向闭环。

![Go2 SuperMimic 与在线载荷辨识总框架](figures/go2_supermimic_payload_framework.png)

总图直接对照了你给的原始 SuperMimic 框架：(a) 是原来的世界模型拟合、盲 MoE 策略和想象更新；(b) 保留这些模块，并新增一条质量 GRU 支路；(c) 是实际部署保留的前向控制闭环。质量辨识器不是替换世界模型或 actor 的新总控模块，而是并行读取同一段历史，输出一个同时送给 actor 和想象动力学模型的显式质量条件。

![质量辨识器的训练信号与可微世界模型连接](figures/go2_payload_estimator_detail.png)

细图展开新增支路：GRU 从 20 帧历史估计附加载荷；真实质量标签提供直接监督；冻结的可微 Go2 世界模型根据估计质量预测稳定转移，预测误差再沿质量输入反传到 GRU。世界模型参数不更新，只有辨识器参数由这项残差训练。跨越加重事件的转移不用于动力学残差，但仍保留质量标签监督。

## 2. 与 REA 论文的关系：哪些沿用了，哪些没有声称复现

REA 的核心做法是先用随机化后的身体参数训练一个跨本体基础策略，再冻结这个策略，用历史适应器从短历史中监督估计身体参数；部署时只保留适应器和冻结的条件化策略。论文中的适应器输入历史 h_t，输出显式参数或隐变量，策略再根据当前观测和估计参数输出动作。论文主要用 LSTM、Transformer 和多种身体参数，论文本身没有 SuperMimic 的可微世界模型。

本地实现保留了这个信息流，但范围更窄，也更适合当前 Go2 载荷实验：

| 项目 | REA 论文 | 当前 Go2 实现 |
|---|---|---|
| 变化的身体参数 | 关节位置/力矩范围、trunk mass 等多种参数 | 只显式辨识相对名义 Go2 的附加载荷质量 m∈[0,10] kg |
| 历史适应器 | LSTM + Transformer，输出显式或 latent embodiment | 独立 GRU(47,128) + MLP，输出标量 m_hat；另一条原有 MoE 历史编码器输出 z 和 v_hat |
| 策略 | 条件化 base policy | 保留 MoE 的 z、v_hat 和当前观测，再拼接 m_hat/10 输出 12 维动作 |
| 训练组织 | 基础策略训练和适应器训练是两个明确阶段 | 一个 iteration 内交替更新世界模型、辨识器、actor 和 critic；不是论文两阶段的逐字复现 |
| 世界模型 | 未使用可微世界模型辨识参数 | 使用 8 步可微动力学模型；辨识器的稳定单步残差对 m_hat 反向传播 |
| 部署 | 适应器和冻结 base policy 前向推理 | 只部署 GRU + MoE actor + PD；没有世界模型、critic、optimizer、oracle mass 或在线反向传播 |

因此，本文的“参考 REA”表示采用其历史适应和条件化控制范式；本文的“SuperMimic + 在线辨识”表示在这个范式上增加可微动力学一致性训练，而不是声称复现论文的全部网络和实验设置。

### 对照你给的原始框架：辨识器具体插在哪里

原框架的主线是“回放数据训练可微世界模型；短历史进入 blind MoE actor；actor 与 world model 在想象轨迹中一起支持策略更新”。载荷版本保留了这条 SuperMimic 主线，并在历史输入处并联新增一个 GRU：原 MoE 分支继续生成历史潜变量和速度估计，新 GRU 分支把同样的本体历史映射为 `m_hat`，范围为 0–10 kg。两条支路在 actor 输入处汇合，因此策略既看原先的运动特征，也看显式的估计载荷。

| 信息流位置 | 原始 SuperMimic 框架 | 本次载荷方案新增的部分 |
|---|---|---|
| 历史编码 | 5 帧 blind MoE，图中为 8 个专家 | 20 帧历史并行进入原 MoE 编码器和新增质量 GRU |
| actor 输入 | MoE 的历史特征 | 保留原 MoE 的潜变量、速度估计和当前观测，再加归一化 `m_hat/10` |
| 想象动力学 | world model 根据状态和动作展开轨迹 | 同一个可微 world model 额外以 `m_hat` 为动力学条件 |
| GRU 训练 | 没有质量估计器 | 质量标签监督 + 冻结 world model 的稳定转移残差 |
| 部署 | 历史编码器、actor、PD | MoE、质量 GRU、条件化 actor、PD；world model 和训练标签不部署 |

所以新增 GRU 放在“本体历史进入策略”的位置，与 MoE 并行。它不替换策略，不直接输出关节目标，也不负责在线更新网络权重；它提供一个估计的身体参数，让已有的策略和可微动力学想象都能按当前载荷条件工作。

`m_hat` 还有第二个消费者：SuperMimic imagination 每步用它条件化可微动力学模型。于是质量辨识不只靠“估计值要接近仿真标签”，还要让该质量能解释观测到的物理状态变化。其实现损失为 `L_id = 1.0 × L_sup + 0.25 × w × L_dyn`：`L_sup` 是质量标签 Smooth-L1，`L_dyn` 是冻结世界模型的稳定单步物理残差，`w` 在前 100 次辨识更新中线性 warm-up。此处冻结的是模型权重；梯度仍经过模型对质量输入的导数传回 GRU。actor 的想象回报路径对 `m_hat` 做 detach，避免策略奖励反向改写质量标定。

这里的“在线”是推理期每个 20 ms 控制周期都用最新历史前向重估 `m_hat`，不是在机器人运行时更新 GRU/actor 权重。也不是把新 GRU 挂到旧 baseline checkpoint 上直接用：payload 模型增加了 GRU 参数和 actor 质量输入，本次 `resume: null` 从头联合训练世界模型、MoE actor、质量 GRU 和 critic。旧模型结构不能直接承接这个检查点。

## 3. 仿真任务和信息边界

仿真使用 Unitree Go2 平地速度跟踪任务。名义 Go2 base body 的质量作为零点；每个环境开始时额外载荷从 0–5 kg 均匀采样，回合中以 0.5 概率在控制步 100、150、200、250 或 300 之一再增加 5 kg，所以训练会覆盖 0–10 kg 的相对载荷。载荷通过 MuJoCo-Warp 的 `sim.model.body_mass` 原位修改，并调用 `sim.recompute_constants(RecomputeLevel.set_const)`；它近似为放在 base 质心处的点质量，没有单独建模安装偏心或惯量变化。

策略每个控制周期看到的本体帧共 47 维：机身角速度 3、投影重力 3、12 个关节位置偏移、12 个关节速度、上一动作 12、速度指令 3、步态相位正余弦 2。历史按旧到新的顺序组成 `[B, 20, 47]`，20 个控制采样约为 0.4 s。历史中没有真实线速度、接触真值、仿真器质量或 `TaskState.context`。训练回放另外保存真实 `TaskState`、真实质量和 next state，仅用于世界模型、监督损失和 critic 等训练支路；这部分信息不会沿 actor 的部署输入路径泄漏。

这条边界决定了“在线辨识”的含义：突然加重的瞬间，策略并不知道发生了什么，只能先执行上一周期附近的动作；载荷改变动力学后，新的姿态、速度和关节运动进入历史，GRU 再从这段历史估计质量，actor 随估计值改变动作。它是每 20 ms 重新前向估计，不是每 20 ms 做一次网络参数优化。

## 4. 训练期的完整数据流

### 4.1 采集一段真实交互并写入 replay

每个 iteration 先在 1024 个并行环境中平均采集 2.5 个真实控制步（2、3 步交替）。仿真器执行 PD 后得到真实 next state，回放条目包含当前物理状态、20 帧历史、动作、next state、终止掩码和当前质量上下文。训练配置 `warmup_iterations=0`，所以 replay 一旦有足够的 8 步窗口，就进入下面的交替更新；不存在先完整训练一套世界模型再开始策略训练的隐藏阶段。

### 4.2 用真实窗口训练可微世界模型 F_theta

从 replay 取 `wm_batch=512`、`wm_window=8` 的窗口。世界模型接收当前状态 s_t、动作 a_t、上一动作、地形和当前物理 context，按自回归方式预测后续物理状态。Go2 模型使用结构化位姿积分，并带有接触/力等辅助输出；奖励和软终止由任务解析函数计算，世界模型本身不是奖励模型。

世界模型损失把预测的真实 next 与 replay 中记录的 next 对齐。真实质量只在训练支路进入 `supervised_model_input`，而且是当前记录状态的质量，不读取未来 next 的质量，因此没有用“未来真值”泄漏当前参数。一次 iteration 中执行两次世界模型更新。

### 4.3 用监督和可微动力学残差训练载荷辨识器 f_eta

同一个窗口的首个转移被用于辨识器更新。GRU 读取完整 20 帧历史：

```text
m_hat_t = f_eta(H_t), 0 <= m_hat_t <= 10 kg
```

辨识器的损失由两部分组成：

```text
L_id = 1.0 * L_sup + 0.25 * w(k) * L_dyn
w(k) = min(1, k / 100)
```

其中 `L_sup` 是 `m_hat` 与当前真实附加载荷的 Smooth-L1 监督；`L_dyn` 将 `m_hat` 代入冻结的 `F_theta(s_t, a_t, m_hat_t)`，再与真实 next 的物理残差比较。只要质量在该转移前后保持不变，就让这条残差参与训练；跨越突然加重的转移会屏蔽 `L_dyn`，但仍保留质量标签监督，避免把“参数发生跳变”错误当成固定参数动力学误差。

#### `L_dyn` 的逐项计算

训练循环对每个采样窗口先调用 `fit_model`，完成一次世界模型优化器更新，然后立即调用 `fit_embodiment`。所以 `L_dyn` 使用刚由该窗口的真实转移监督更新过的 `F_theta`。对 replay 中一个长度为 8 的窗口，辨识器只取窗口起点的历史、状态、动作和第一个 next state。批量大小记为 `B`，世界模型物理误差宽度记为 `D=80`。实现对应 `Learner.fit_embodiment`：

```text
H_i              = window.history[i]
s_i              = window.initial[i]
a_i              = window.actions[i, 0]
s_i_plus         = window.targets[i, 0]
m_i              = embodiment_mass(s_i)
m_i_plus         = embodiment_mass(s_i_plus)
m_hat_i          = f_eta(H_i)
s_hat_i_plus     = F_theta(s_i, a_i, embodiment_hat=m_hat_i)
```

`m_i` 和 `m_i_plus` 是相对名义 Go2 base mass 的附加质量，单位为 kg。`m_hat_i` 由 GRU 和输出头给出，范围为 0–10 kg。调用 `F_theta` 时，输入中的载荷质量槽位使用 `m_hat_i`，而摩擦、质心偏移、编码器偏置、地形等其他上下文沿用 replay 记录的值。状态、动作和实测 next state 都来自仿真记录。

世界模型先得到预测状态，再由 Go2 任务的误差函数构造 80 维误差向量：

```text
e_i = model_error(s_i, s_hat_i_plus, s_i_plus, s_i)
     = [generalized_state_error(s_hat_i_plus, s_i_plus),
        independent_auxiliary(s_hat_i_plus) - independent_auxiliary(s_i_plus)]
```

80 维具体由以下分量组成：

| 分组 | 分量 | 维数 | 计算内容 |
|---|---|---:|---|
| 广义状态误差 | 机身位置 | 3 | 预测与实测 next state 的 xyz 位置差，按实测目标 yaw 坐标表达 |
| 广义状态误差 | 机身朝向 | 3 | 相对旋转矩阵的 SO(3) 对数映射，表示为三维旋转切空间误差 |
| 广义状态误差 | 机身线速度 | 3 | 预测与实测线速度差，按目标机身坐标表达 |
| 广义状态误差 | 机身角速度 | 3 | 预测与实测角速度差，按目标机身坐标表达 |
| 广义状态误差 | 12 个关节位置 | 12 | 预测与实测关节角差 |
| 广义状态误差 | 12 个关节速度 | 12 | 预测与实测关节角速度差 |
| 辅助量误差 | 关节加速度 | 12 | 预测与实测关节加速度差 |
| 辅助量误差 | 足端接触量 | 4 | 四个足端各一个接触值，想象预测侧使用接触概率 |
| 辅助量误差 | 足端接触力 | 12 | 四足各自 xyz 三方向的接触力差 |
| 辅助量误差 | 关节力矩 | 12 | 12 个关节的执行器力矩差 |
| 辅助量误差 | 腿部碰撞接触力 | 1 | 腿部地面接触历史汇总出的单一碰撞力差 |
| 辅助量误差 | 机身角动量 | 3 | heading 坐标系下的三轴角动量差 |

因此广义状态部分为 `3+3+3+3+12+12=36` 维，辅助量部分为 `12+4+12+12+1+3=44` 维，合计 80 维。各维除以世界模型的误差尺度 `sigma_d` 后平方并取均值：

```text
r_i = mean_d ((e_i[d] / stopgrad(sigma_d)) ** 2)
q_i = window.valid[i, 0] and abs(m_i_plus - m_i) < 1e-5
L_dyn = sum_i(q_i * r_i) / max(sum_i(q_i), 1)
```

`sigma_d` 来自 `Go2WorldModel.loss_scale()`，其统计量在本项中被 detach。质量在这一步前后发生变化的样本，以及无效窗口样本，令 `q_i=False`，不贡献动力学残差。如果批次没有稳定有效样本，分子为零且分母钳制为 1，因此该批 `L_dyn=0`。质量监督 `L_sup` 仍对跨越突加载荷事件的样本生效。

代码实际先求每个样本 80 维归一化误差的均方，再按 `q_i` 做批次平均。因此每个有效样本等权，误差各维则由 `sigma_d` 进行尺度归一化。足端平面速度由结构化状态积分和运动学计算产生，不单独进入这 44 维辅助误差。它不是直接让 GRU 输出拟合下一个状态，也不是对整个 8 步窗口累加残差。本实现只使用窗口的第一个稳定转移。

#### 梯度如何穿过冻结的世界模型

一次辨识器更新有两个相加的梯度来源。监督项直接把预测质量拉向仿真标签。动力学项先把预测质量送入世界模型，利用预测状态与实测 next state 的偏差得到损失，再通过世界模型对质量输入的导数回传到 GRU：

```text
质量辨识器参数 eta
        ↓
历史编码 m_hat = f_eta(H)
        ↓
世界模型输入中的 payload-mass 槽位
        ↓
输入归一化 → F_theta 网络 → 输出反归一化
        ↓
结构化状态积分 → 预测 next state
        ↓
与实测 next state 的归一化物理误差 → L_dyn
```

对应的链式导数为：

```text
dL_dyn/deta
  = (dL_dyn/ds_hat_plus)
  · (ds_hat_plus/dF_theta_output)
  · (dF_theta_output/dm_hat)
  · (dm_hat/deta)
```

`with frozen(self.model)` 会临时关闭世界模型参数的 `requires_grad`，并在上下文退出后恢复。PyTorch 因而不会从这次 `L_dyn.backward()` 为 `F_theta` 参数计算新梯度，但仍会对前向运算关于输入 `m_hat` 求导。因此，梯度能穿过固定的网络权重、输入归一化、结构化积分和误差计算回到质量输入，再回到 GRU 参数。`fit_embodiment` 不调用世界模型优化器。世界模型上一次监督更新留下的梯度张量可能暂时还在参数的 `.grad` 中，但这次辨识器更新不会改写或应用它们，下一次 `fit_model` 会先调用 `model_optimizer.zero_grad()` 清空它们。

下面这些量在本次辨识反传中作为常量使用：真实质量标签 `m_i` 和 `m_i_plus`、replay 的状态与动作、实测 next state、有效性掩码 `q_i`、误差尺度 `sigma_d`。它们没有通向辨识器参数的梯度。监督损失的梯度为 `dL_sup/deta = (dL_sup/dm_hat)(dm_hat/deta)`，总梯度为：

```text
dL_id/deta = c_sup * dL_sup/deta + c_dyn * w(k) * dL_dyn/deta
```

当前配置下 `c_sup=1.0`、`c_dyn=0.25`。`w(k)=min(1, k/100)` 根据已成功完成的辨识器更新数 `k` 计算，前 100 次成功更新逐步增加动力学项权重。每轮调用两次 `fit_embodiment`，所以在没有跳过更新时约 50 个 iteration 后达到完整权重。反向传播后只对 `embodiment_encoder` 和 `embodiment_head` 的参数做梯度裁剪，并由独立 Adam 优化器更新。

```mermaid
flowchart LR
    H[20 帧本体历史 H] --> E[GRU 与质量头 f_eta]
    E --> MH[估计质量 m_hat]
    MH --> MI[世界模型质量输入槽位]
    S[回放状态 s 与动作 a] --> WM[冻结参数的可微 F_theta]
    MI --> WM
    WM --> SP[预测状态 s_hat_plus]
    T[实测 next state s_plus] --> ERR[尺度归一化物理误差]
    SP --> ERR
    ERR --> LD[L_dyn]
    LD -. 输入梯度 .-> MH
    SL[真实质量标签 m] --> LS[L_sup]
    MH --> LS
    LS --> LI[加权辨识器损失 L_id]
    LD --> LI
    LI --> UP[只更新 f_eta 参数]
```

这也说明了监督项和动力学项的分工。`L_sup` 让质量数值接近可用的训练标签，`L_dyn` 让估计质量同时能解释该时刻的真实动力学转移。

### 4.4 用估计质量进行 SuperMimic 想象轨迹优化

世界模型和辨识器更新后，从 replay 再取 512 个真实 seed。每个 seed 从真实 s_t、H_t 出发，展开 24 个 imagined steps：

1. actor 根据历史计算 `z、v_hat、当前观测和 m_hat`，输出动作；
2. 用同一历史得到的 `m_hat.detach()` 条件化 `F_theta`，预测下一状态；
3. 由任务函数计算速度跟踪、姿态稳定、存活和终止相关奖励；
4. 将预测观测追加回 20 帧历史，继续下一步。

想象 rollout 中不把真实质量替换进 actor 或动力学，而是使用历史估计质量；`m_hat` 在这条策略回报路径上 detach，所以 imagined return 不会反过来扭曲质量标定。世界模型在策略更新时也冻结参数，但动作和状态仍可通过可微 F_theta 传播梯度。actor 用 24 步 imagined return 更新，并在真实 seed 上额外保留 `v_hat` 与真实机身线速度的监督；critic 用 detached imagined features 和 0.99/0.95 的 gamma/lambda 计算 lambda-return 更新。

这就形成一次完整 iteration：

```text
真实采集 → replay
        → fit_model(F_theta) → fit_embodiment(f_eta)
        → 真实 seed → 24 步 F_theta imagination → actor / critic
        → 下一轮真实采集
```

正式运行的配置为 `wm_updates=2、wm_batch=512、wm_window=8、imag_batch=512、horizon=24`，共 3000 个 iteration；因此总计是 6000 次世界模型更新、6000 次辨识器更新和 3000 次 actor 控制更新。当前正式 run 使用从头随机初始化的模型，`resume: null`，没有接续原来的 20k baseline。

## 5. 部署期从“0 kg”到“突然 +5 kg”到底发生什么

部署时只加载固定 checkpoint。每 20 ms 执行以下顺序：

1. 将最新本体帧推入滚动的 20 帧历史 H_t；
2. MoE history encoder 输出潜特征 `z` 和机身线速度估计 `v_hat`，GRU 输出 `m_hat`；
3. `PayloadMoeActor` 拼接 `z、v_hat、归一化当前观测、m_hat/10`，输出 12 维动作；
4. 目标关节位置为默认姿势加动作缩放，经 PD 执行；
5. Go2 产生下一帧观测，回到第 1 步。

仿真中的 PD 参数为 `Kp=(20,20,40)`、`Kd=(1,1,2)`（hip/thigh/calf），物理步长 0.005 s、decimation 4、策略周期 0.02 s。突加 5 kg 后，第一拍动作仍由旧历史决定；几拍之后，运动响应进入历史，`m_hat` 改变，条件化 actor 调整动作。部署链路没有读取 `sim.model.body_mass`、`TaskState.context` 或任何 oracle mass，也没有运行 F_theta、critic、MPC 或在线 Adam。

## 6. V1 历史训练与评测（仅作对照）

正式 run 使用 RTX 4080 SUPER、1024 个并行环境，3000/3000 iteration 完成，运行约 12 分 26 秒。配置快照在 [go2_payload_s1_4080.json](../logs/supermimic/configs/go2_payload_s1_4080.json)，最终 checkpoint 为：

```text
logs/supermimic/go2_supermimic/2026-11-17_00-54-51_769213_payload-s1-1024/model_3000.pt
```

| 指标 | 已记录结果 |
|---|---:|
| 累计环境步数 | 7,690,240 |
| 累计 imagined steps | 36,864,000 |
| 最后一轮平均奖励 | 78.73 |
| 最后一轮平面线速度 RMSE | 0.1504 m/s |
| 最后一轮 world model loss | 0.3228 |
| 最后一轮报告失败次数 | 0 |

训练曲线（原始 baseline 与本次载荷自适应 run）见下图和同目录 CSV。baseline 是 64 环境、1000→5000→20000 的 warm-start 链；载荷实验是 1024 环境、从头开始的 3000 轮，两者预算不同，图用于观察各自趋势，不能当作严格同预算比较。

![Go2 SuperMimic baseline and payload-adaptive training curves](figures/go2_supermimic_training_curves.png)

评测使用同一 checkpoint、同一仿真种子、8 个环境、8 秒、固定速度命令 `(vx, vy, wz)=(0.5, 0, 0)`，在 3.0 s 给所有环境增加 5 kg。表中的 RMSE 是平面线速度误差范数；历史字段沿用了旧的 `vx_rmse` 名称，但计算包含 xy 两个分量。

| 分支 | 突变前平面线速度 RMSE | 突变后平面线速度 RMSE | 突变后最大误差 | 跌倒环境 |
|---|---:|---:|---:|---:|
| 无显式质量条件（质量输入固定 0） | 0.139 m/s | 0.150 m/s | 0.360 m/s | 0 / 8 |
| 历史估计（部署路径） | 0.133 m/s | 0.120 m/s | 0.294 m/s | 0 / 8 |
| Oracle（仅离线评测） | 0.140 m/s | 0.121 m/s | 0.307 m/s | 0 / 8 |

历史估计分支的突变后 RMSE 相比无显式质量条件分支降低约 20.0%，这是固定速度、单种子、8 环境配对结果。突变后约 0.4 s 的 8 环境平均估计质量为 4.96 kg；全部环境都曾进入并连续保持在 ±0.5 kg 区间，平均首次稳定延迟 0.435 s，最大 0.46 s。整个突变后窗口的质量 RMSE 为 1.0818 kg、平均估计质量为 4.4585 kg，因此“0.4 s 时进入区间”不能解读成整个窗口始终无偏地保持在 5 kg 附近。Oracle 只用于离线对照，部署策略没有真实质量输入。

演示视频位于：

```text
logs/supermimic/go2_supermimic/2026-11-17_00-54-51_769213_payload-s1-1024/videos/play/rl-video-step-0.mp4
```

## 7. V1 复现命令

训练：

```bash
uv run --no-sync python scripts/train.py Unitree-Go2-SuperMimic-Flat \
  --task-config logs/supermimic/configs/go2_payload_s1_4080.json \
  --num-envs 1024 --device cuda:0 --max-iterations 3000 \
  --save-interval 500 --log-interval 25 --metric-interval 10 \
  --run-name payload-s1-1024
```

播放固定 checkpoint：

```bash
uv run --no-sync python scripts/play.py Unitree-Go2-SuperMimic-Flat \
  --checkpoint-file logs/supermimic/go2_supermimic/2026-11-17_00-54-51_769213_payload-s1-1024/model_3000.pt \
  --num-envs 1 --device cuda:0 --viewer viser
```

录制包含 3 s 行走和 3 s 突加 5 kg 的演示：

```bash
uv run --no-sync python scripts/demo_go2_payload.py \
  --checkpoint-file logs/supermimic/go2_supermimic/2026-11-17_00-54-51_769213_payload-s1-1024/model_3000.pt \
  --num-envs 1 --seconds 10 --shock-step 150 --device cuda:0
```

运行物理质量修改、actor 输入隔离、世界模型质量梯度和 TorchScript 检查：

```bash
uv run --no-sync python tools/validate_go2_payload_adaptation.py --device cuda:0 --num-envs 4
```

## 8. V1 阶段结论与限制

本次实验已经验证了一个可运行的闭环：仿真中突然增加 5 kg 后，策略不读取真实质量，历史估计分支仍完成速度跟踪，8 个评测环境都没有跌倒。结果支持“历史质量估计 + 条件化策略”在这一个固定速度、单种子载荷事件上的有效性；它还不足以证明跨种子、跨速度、跨地形或真机鲁棒性。

当前需要明确保留的限制有三项：第一，负载是质心点质量，没有偏心和惯量变化；第二，动力学一致性损失只用了窗口首个稳定单步，没有做完整多步辨识残差；第三，没有做 `dynamics_coef=0` 的纯监督辨识消融，也没有多种子统计。因此不能把 20.0% 改善单独归因于可微世界模型，也不能把本地实现描述成 REA 的完整复现。

下一阶段应在相同 checkpoint 和相同环境种子下加入纯监督辨识消融，多种子、多速度、不同突变时刻和地形评测，并把稳定窗口内的多步模型残差加入 `L_dyn`；之后再评估偏心负载、转动惯量变化和真实硬件延迟对闭环的影响。

## 9. V2 姿态稳定性修复与正式对照

### 9.1 诊断依据和训练调整

观察到的倾斜并非主要由 5 kg 质量突变触发：V1 在突变前合成倾角均值约为 7.33°，原策略约为 1.36°。V1 的历史估计质量能改善突加载后的速度误差，但其姿态仍差于原策略。因此 V2 保留直接修改 `robot/base` 质量、历史质量 GRU、条件化 MoE actor 和可微世界模型辨识路径，从头完整训练 20,000 轮，并把 `body_orientation_l2` 权重由 -0.2 调为 -2.0。

V2 配置为 [go2_payload_posture_v2.json](../configs/go2_payload_posture_v2.json)。训练由 [长训练验收测试](../tests/training/test_go2_payload_posture_training.py) 显式调用原训练入口，20,000/20,000 轮完成；`runner_internal_seconds=4894.08` 秒（约 81.6 分钟），`training_completed=true`、`success=true`，累计 51,210,240 个真实仿真步。完整日志、配置快照、ONNX 和 checkpoint 在 `logs/supermimic/go2_supermimic/2026-11-20_00-44-13_501786_payload-posture-v2-s0-20k/`。

训练最终轮并不是最佳模型。我们用相同的单种子诊断检查了 5,000、10,000、15,000 和 20,000 轮保存点，突加载后平均倾角依次约为 3.27°、7.43°、2.96°、7.16°。于是对 5,000 和 15,000 轮模型分别开展独立的五种子正式评测。5,000 轮的突加载后倾角均值/P95 为 3.125°/4.645°，速度 RMSE 为 0.0967 m/s；15,000 轮为 2.959°/6.054°、0.1005 m/s。两者均达到预先登记的姿态、速度和零跌倒标准。综合姿态均值、P95、估计器质量误差，选用 15,000 轮 checkpoint；这避免了只按最后训练轮次挑选模型。

### 9.2 五种子配对评测

checkpoint 选择阶段用种子 0–4 对比了 5,000 和 15,000 轮模型；为避免把模型选择数据当作最终验证，又额外保留了完全独立的种子 5–9。以下主表只报告这组未参与模型选择的 holdout。正式协议为 5 个 holdout 种子、每个种子 16 个并行环境、每次 8 秒；命令固定为 `(vx, vy, wz)=(0.5, 0, 0)`，第 150 个控制转移后对所有环境的 `robot/base` 增加 5 kg。原策略与 V2 使用相同命令、事件和种子；每个分支都独立重置相同随机种子。指标是在每个种子内先对环境汇总，再报告五个种子的均值 ± 标准差。

| 指标 | V2 15,000 轮估计质量 | 同一 V2 输入固定 0 kg | 原 quadruped_lab 策略 |
|---|---:|---:|---:|
| 突加载前平面速度 RMSE (m/s) | 0.1383 ± 0.0051 | 0.1419 ± 0.0035 | 0.0901 ± 0.0026 |
| 突加载后平面速度 RMSE (m/s) | 0.1030 ± 0.0053 | 0.1271 ± 0.0056 | 0.0999 ± 0.0016 |
| 突加载前平均合成倾角 (°) | 2.681 ± 0.079 | 2.703 ± 0.132 | 1.417 ± 0.059 |
| 突加载后平均绝对 roll (°) | 1.677 ± 0.040 | 1.554 ± 0.046 | 2.304 ± 0.052 |
| 突加载后平均绝对 pitch (°) | 2.072 ± 0.077 | 2.036 ± 0.165 | 1.568 ± 0.053 |
| 突加载后平均合成倾角 (°) | 2.948 ± 0.068 | 2.836 ± 0.096 | 3.026 ± 0.038 |
| 突加载后合成倾角 P95 (°) | 6.118 ± 0.148 | 6.127 ± 0.367 | 4.795 ± 0.130 |
| 跌倒环境比例 | 0 / 80 | 0 / 80 | 0 / 80 |
| 全后加载窗口质量估计 RMSE (kg) | 0.945 ± 0.008 | 不适用 | 不适用 |
| 突变后 0.4 s 的估计质量 (kg) | 4.714 ± 0.046 | 不适用 | 不适用 |

V2 在独立 holdout 上满足本次预先设定的验收线：突加载后平均合成倾角不超过 4.5°、P95 不超过 7.5°，速度 RMSE 不高于原策略均值 0.02 m/s 以上，且跌倒比例为零。它在突加载后的姿态均值略低于原策略，但 P95 仍高约 1.32°；原策略加重前更平稳，V2 的加重前速度跟踪也较差，因此不能说 V2 整体优于原策略。

对于质量辨识本身，同一 V2 actor 固定输入 0 kg 时，holdout 载荷后速度 RMSE 为 0.1271 m/s；历史质量估计输入为 0.1030 m/s，降低约 19.0%。与此同时，零质量分支的平均倾角 2.836°略低于辨识分支 2.948°。因此数据支持“质量估计改善这项载荷后速度跟踪”，不支持“质量估计本身改善机身姿态”；本轮姿态修复来自训练调整和 checkpoint 选择。

种子 0–4 的模型选择评测单独保存在 `payload_posture_v2_15000_5seed/`；该组结果同样通过验收（估计分支载荷后速度 RMSE 0.1005 m/s、平均倾角 2.959°、P95 6.054°、质量 RMSE 0.934 kg）。主结论依据 seeds 5–9，而不是这组 checkpoint 选择数据。

V2 的完整训练曲线包含直立误差代理、线速度跟踪奖励、质量估计 RMSE 和世界模型拟合损失：

![V2训练过程诊断曲线](../logs/supermimic/evaluations/payload_posture_v2_training_curves.png)

对于质量辨识本身，同一 V2 actor 固定输入 0 kg 时，载荷后速度 RMSE 为 0.1263 m/s；历史质量估计输入为 0.1005 m/s，降低约 20.4%。与此同时，零质量分支的平均倾角 2.708°略低于辨识分支 2.959°。因此数据支持“质量估计改善这项载荷后速度跟踪”，不支持“质量估计本身改善机身姿态”；本轮姿态修复来自训练调整和 checkpoint 选择。

### 9.3 曲线、视频和复现

最终模型 checkpoint：

`logs/supermimic/go2_supermimic/2026-11-20_00-44-13_501786_payload-posture-v2-s0-20k/model_15000.pt`

V2 独立 holdout 评测的 [JSON](../logs/supermimic/evaluations/payload_posture_v2_15000_holdout_5seed/evaluation.json)、[时序 CSV](../logs/supermimic/evaluations/payload_posture_v2_15000_holdout_5seed/timeseries.csv)、速度/姿态对照图和质量估计图保存在 holdout 目录。种子 0–4 的 checkpoint 选择评测和演示视频在 `payload_posture_v2_15000_5seed/`。另有 5,000 轮五种子复核在 `payload_posture_v2_5000_5seed/`；训练保存点筛选摘要和图在 `logs/supermimic/evaluations/payload_posture_v2_checkpoint_selection.*`。

质量辨识器估计和真实突加载曲线：

![V2 GRU质量估计与仿真真实附加质量的配对种子均值](../logs/supermimic/evaluations/payload_posture_v2_15000_holdout_5seed/mass_estimate_vs_true.png)

突加载前后速度、roll、pitch 和合成倾角对照：

![V2辨识策略与原策略的姿态和速度时序](../logs/supermimic/evaluations/payload_posture_v2_15000_holdout_5seed/posture_velocity_comparison.png)

演示视频采用统一的斜前侧视角，能够看到机身和四条腿。自适应策略 [go2_payload_adaptive_front_quarter.mp4](../logs/supermimic/evaluations/payload_posture_v2_15000_5seed/go2_payload_adaptive_front_quarter.mp4) 与原项目基础策略 [go2_payload_baseline_front_quarter.mp4](../logs/supermimic/evaluations/payload_posture_v2_15000_5seed/go2_payload_baseline_front_quarter.mp4) 使用相同的 0.5 m/s 前进命令、相机、初始朝向、10 秒时长和 3.00 s 的 +5 kg 机身质量突变。质量事件通过“无附加质量”／“+5.0 kg ADDED”字幕标出；字幕由预先安排的事件时间生成，策略只读取本体历史。两段视频均为 1280×720、10 秒、500 帧，已用 FFprobe 检查并抽帧确认视角和事件提示。

演示复现命令（基础策略只替换检查点和标签，其余参数相同）：

```bash
uv run --no-sync python scripts/demo_go2_payload.py \
  --checkpoint-file logs/supermimic/go2_supermimic/2026-11-20_00-44-13_501786_payload-posture-v2-s0-20k/model_15000.pt \
  --device cuda:0 --seconds 10 --shock-step 150 --increment-kg 5 \
  --policy-label 'ADAPTIVE SUPERMIMIC' --camera-azimuth 35 --camera-elevation -18 \
  --camera-distance 2.2 --initial-yaw 0 \
  --output-video logs/supermimic/evaluations/payload_posture_v2_15000_5seed/go2_payload_adaptive_front_quarter.mp4

uv run --no-sync python scripts/demo_go2_payload.py \
  --checkpoint-file logs/supermimic/go2_supermimic/2026-11-16_18-36-23_440223_local-4080-flat-20000/model_20000.pt \
  --device cuda:0 --seconds 10 --shock-step 150 --increment-kg 5 \
  --policy-label 'QUADRUPED-LAB BASELINE' --camera-azimuth 35 --camera-elevation -18 \
  --camera-distance 2.2 --initial-yaw 0 \
  --output-video logs/supermimic/evaluations/payload_posture_v2_15000_5seed/go2_payload_baseline_front_quarter.mp4
```

![3.2秒演示帧：机身基础质量增加5kg提示](../logs/supermimic/evaluations/payload_posture_v2_15000_5seed/video_frame_3p2s.png)

复现正式对照：

```bash
uv run --no-sync python scripts/evaluate_go2_payload.py \
  --payload-checkpoint logs/supermimic/go2_supermimic/2026-11-20_00-44-13_501786_payload-posture-v2-s0-20k/model_15000.pt \
  --baseline-checkpoint logs/supermimic/go2_supermimic/2026-11-16_18-36-23_440223_local-4080-flat-20000/model_20000.pt \
  --num-envs 16 --seconds 8 --shock-step 150 --increment-kg 5 --command-vx 0.5 \
  --seeds 5,6,7,8,9 --device cuda:0
```

复现可见负载演示：

```bash
uv run --no-sync python scripts/demo_go2_payload.py \
  --checkpoint-file logs/supermimic/go2_supermimic/2026-11-20_00-44-13_501786_payload-posture-v2-s0-20k/model_15000.pt \
  --num-envs 1 --device cuda:0 --seconds 10 --shock-step 150 --increment-kg 5 \
  --output-video logs/supermimic/evaluations/payload_posture_v2_15000_5seed/go2_payload_step_visible.mp4
```
