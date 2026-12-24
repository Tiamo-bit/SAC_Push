# 用 SAC 训练 MuJoCo 单臂机械臂推方块

目标是用 PyTorch 从零实现 Soft Actor-Critic（SAC），让 Fetch 机械臂学会从合适的方向接近方块，把它推到桌面上的目标位置，并尽量让它留在那里。

**[查看 50 万步训练报告](./REPORT.md)** · 评估成功率、方块与目标的最终距离、回合奖励及 SAC 训练曲线

第一版使用 Gymnasium-Robotics 的 `FetchPushDense-v4`。MuJoCo 计算接触、摩擦和关节运动，环境负责把末端移动指令转换为机械臂运动。我们负责状态处理、策略学习、训练和评估。

## 1. 先看两条循环

```text
交互    状态 s → Actor → 动作 a → 环境 step → 奖励 r、下一状态 s'、终止信息
          ↑                                     │
          └── 继续用 s' 或重置后的初始状态 ────────┤
                                                ↓
                                   Replay Buffer 存储整条经验
                                                ↓ 随机采样
学习    更新 Critic → 更新 Actor → 调整 α → 软更新目标 Critic
```

`train.py` 协调这两条循环。刚开始先用随机动作收集经验。经验足够后，智能体可以从以前的策略收集的数据中学习，这就是 SAC 的离策略（off-policy）特点。

- **Step** 是一次环境交互。
- **Episode** 是从重置到回合结束的一段交互。默认每回合 50 步，跑满 10,000 回合就是 50 万步。
- **Update** 是一次学习流程。每个环境步可以对应零次、一次或多次更新。

## 2. 文件与职责

以下是计划中的完整结构。当前先写 `envs/push_env.py` 和 `tests/test_env.py`，后续文件按开发进度创建。各包中的 `__init__.py` 可以保持空白。

```text
Push_RL/
├── config.py                 学习率、折扣因子、网络大小、训练步数等
├── train.py                  创建模块，组织交互、学习、记录和保存
├── evaluate.py               加载模型，用确定性动作评估或演示
├── envs/
│   └── push_env.py           创建环境，将观测字典转换为状态向量
├── agents/
│   ├── actor.py              随机策略网络
│   ├── critic.py             两个独立的 Q 网络
│   └── sac.py                选择动作，计算损失，更新和保存网络
├── utils/
│   ├── replay_buffer.py      保存经验，随机采样
│   ├── logger.py             写入训练指标
│   └── seed.py               设置随机种子
├── tests/
│   ├── test_env.py
│   ├── test_buffer.py
│   ├── test_network.py
│   └── test_sac.py
├── checkpoints/              模型权重与恢复训练所需的状态
├── logs/                     TensorBoard 日志
└── videos/                   评估录像
```

## 3. 环境交互与数据约定

`env.reset()` 返回 `obs, info`。`env.step(action)` 返回 `obs, reward, terminated, truncated, info`，这里的 `obs` 已经是执行动作后的观测。

### 状态

| 观测字典的键 | 形状 | 含义 |
|---|---|---|
| `observation` | `(25,)` | 夹爪和方块的运动信息 |
| `achieved_goal` | `(3,)` | 方块当前的三维坐标 |
| `desired_goal` | `(3,)` | 目标的三维坐标 |

`observation` 各段的含义如下。切片右端不包含在内。

| Python 切片 | 内容 |
|---|---|
| `0:3` | 夹爪位置 |
| `3:6` | 方块位置 |
| `6:9` | 方块相对夹爪的位置 |
| `9:11` | 两个夹指的关节位置 |
| `11:14` | 方块的欧拉角 |
| `14:17` | 方块相对夹爪的线速度 |
| `17:20` | 方块角速度 |
| `20:23` | 夹爪线速度 |
| `23:25` | 两个夹指的关节速度 |

方块位置已经出现在 `3:6`。因此只需按顺序拼接 `observation` 和 `desired_goal`，再转成 `float32`，得到 **28 维状态**。保留目标坐标很重要，同一个方块面对不同目标时，应该从不同方向推。

### 动作与奖励

动作是 **4 维向量** $a=[\Delta x,\Delta y,\Delta z,g]$，各分量范围为 $[-1,1]$。前三项是归一化的末端移动指令，环境负责缩放。第四项控制夹爪开合，Push 任务锁定夹爪，第一版仍保留该维以匹配环境接口。

密集奖励取动作执行后方块到目标的欧氏距离的负值，距离单位为米。

$$
r_t=-\lVert p_{\mathrm{object},t+1}-p_{\mathrm{goal}}\rVert_2
$$

例如，方块距离目标从 20 cm 减到 5 cm 时，对应的单步奖励从 -0.20 提高到 -0.05。夹爪只靠近方块时，若方块没动，奖励就没有改善。训练初期可以通过观察方块是否移动来判断探索是否有效。

### 什么时候重置，什么时候停止估计未来价值

| 情况 | 重置环境 | SAC 目标中保留下一状态的价值 |
|---|---|---|
| 普通交互 | 否 | 是 |
| 仅 `truncated=True`，如达到 50 步 | 是 | 是 |
| `terminated=True`，任务真正终止 | 是 | 否 |

先将本步产生的下一状态存入经验池，再按 `terminated or truncated` 决定是否重置。经验池中的 $d$ 只取 `terminated`。用 `info["is_success"]` 判断任务是否成功，成功后仍可能继续交互。

## 4. 经验回放池

一条经验是 $(s,a,r,s',d)$。`ReplayBuffer` 在 CPU 上预分配固定容量的数组，写满后循环覆盖最旧的经验。随机采样可以复用历史经验，并降低相邻时间步之间的相关性。

```text
__init__(capacity, state_dim, action_dim)
    分配五个数组，写入位置和有效数量都设为 0
add(state, action, reward, next_state, terminated)
    在同一行写入五项数据
    写入位置向前移动一格，到末尾后回到开头
    有效数量最多增加到 capacity
sample(batch_size)
    在有效行中随机选取索引，五个数组共用同一组索引
    取出数据，转成张量，送到训练设备
__len__()
    返回有效数量
```

| 数据 | 单条形状 | 批量大小为 256 |
|---|---|---|
| state、next_state | `(28,)` | `(256, 28)` |
| action | `(4,)` | `(256, 4)` |
| reward、terminated | 各占一列 | `(256, 1)` |
| Q 值、动作联合对数概率 | 各一个标量 | `(256, 1)` |

计算损失前检查形状。把 `(256,)` 与 `(256, 1)` 相加会广播成 `(256, 256)`，程序可能继续运行，但计算结果已经错了。

## 5. Actor 和 Critic

### Actor 决定动作

```text
状态 28 → 全连接 256 → ReLU → 全连接 256 → ReLU
                                         ├── 均值 μ，4 维
                                         └── 对数标准差 log_std，4 维
```

`forward(state)` 输出均值和限制在合理范围内的对数标准差。`sample(state)` 通过重参数化采样，让策略梯度能沿着动作传回网络。

$$
\epsilon\sim\mathcal N(0,I),\quad
u=\mu_\theta(s)+\exp(\mathrm{log\_std})\odot\epsilon,\quad
a=\tanh(u)
$$

训练时返回随机动作、修正后的联合对数概率和确定性动作。评估时使用 $\tanh(\mu_\theta(s))$。由于 $\tanh$ 改变了概率密度，对数概率需要按动作维求和并修正。

$$
\log\pi_\theta(a|s)=\sum_i\left[\log\mathcal N(u_i;\mu_i,\sigma_i^2)-\log(1-a_i^2+\varepsilon)\right]
$$

其中 $\varepsilon$ 是防止对零取对数的小正数。

### Critic 估计长期价值

```text
状态 28 与动作 4 拼接为 32 维
    ├── Q1：全连接 256 → ReLU → 全连接 256 → ReLU → 标量
    └── Q2：全连接 256 → ReLU → 全连接 256 → ReLU → 标量
```

`Critic.forward(state, action)` 返回两个 Q 值。两个网络参数独立，取较小值有助于减轻高估。再复制出两个目标 Critic，用于计算较稳定的学习目标。总共是 **1 个 Actor、2 个在线 Critic、2 个目标 Critic**。

## 6. SAC 的一次更新

SAC 同时考虑长期奖励和策略熵。$\gamma$ 控制未来奖励的权重，温度系数 $\alpha$ 控制策略熵的权重。

$$
J(\pi)=\mathbb E\left[\sum_{t=0}^{\infty}\gamma^t
\left(r_t+\alpha\mathcal H(\pi(\cdot|s_t))\right)\right]
$$

`SAC.update(replay_buffer)` 抽取一批经验，按以下顺序调用四个函数。

### ① update_critic(batch)

用当前 Actor 在下一状态采样 $a'\sim\pi_\theta(\cdot|s')$。用目标网络计算 $y$，整个目标计算关闭梯度。

$$
y=r+\gamma(1-d)\left[\min_{i=1,2} Q_{\bar\phi_i}(s',a')-\alpha\log\pi_\theta(a'|s')\right]
$$

用经验池里实际执行的动作 $a$ 计算在线网络的预测值，最小化两个均方误差之和。

$$
L_Q=\mathbb E\left[(Q_{\phi_1}(s,a)-y)^2+(Q_{\phi_2}(s,a)-y)^2\right]
$$

### ② update_actor(states)

在当前状态重新采样动作 $a_\theta$。保持 Critic 参数不变，同时保留 Q 值对动作的梯度。最小化

$$
L_\pi=\mathbb E\left[\alpha\log\pi_\theta(a_\theta|s)-\min_{i=1,2} Q_{\phi_i}(s,a_\theta)\right]
$$

### ③ update_alpha(log_prob)

令 $\beta=\log\alpha$，用 $\alpha=\exp(\beta)$ 保证温度为正。第一版可从目标熵 $\mathcal H_{\mathrm{target}}=-4$ 开始，按训练结果调整。常用的对数温度损失为

$$
L_\beta=-\mathbb E\left[\beta\,\mathrm{stopgrad}\left(\log\pi_\theta(a_\theta|s)+\mathcal H_{\mathrm{target}}\right)\right]
$$

这一步仅更新 $\beta$。策略熵低于目标时，提高温度以鼓励探索。

### ④ soft_update()

初始化时让目标网络与在线网络参数一致。随后对两组 Critic 分别执行软更新。

$$
\bar\phi_i\leftarrow(1-\tau)\bar\phi_i+\tau\phi_i
$$

例如 $\tau=0.005$ 时，每次保留 99.5% 的原目标参数，混入 0.5% 的当前在线参数。

## 7. 训练主循环伪代码

```text
读取 config，设置随机种子，创建训练环境和独立评估环境
获取状态和动作维度，初始化 SAC、经验池和日志
重置训练环境，把初始观测转换成 state

循环直到达到总交互步数
    初期从动作空间随机采样，之后调用 select_action(state)
    执行动作，把返回的观测转换成 next_state
    存入 (state, action, reward, next_state, terminated)
    累加本回合奖励，记录步数

    若达到学习起点且经验足够
        调用 update，记录各项损失和温度系数

    若 terminated 或 truncated
        记录本回合回报、长度和最后一步的成功标志
        重置环境和回合计数，用初始观测生成 state
    否则
        state ← next_state

    定期在独立环境中用确定性动作评估并保存模型

关闭环境和日志
```

`save(path)` 和 `load(path)` 用于保存与加载模型。演示只需策略网络和一致的预处理。若要恢复训练，还应保存在线及目标网络、优化器、温度、步数和经验池等状态。

评估时固定一组种子，记录平均回报、回合末成功率和最终距离。可以另记回合内曾经达到目标的比例，区分“推到过”和“最后停在目标附近”。

## 8. 本机环境与开发检查表

在 Anaconda Prompt 中进入项目。

```bat
conda activate robot-sim
cd /d D:\Push_RL
```

解释器为 `D:\Anaconda\envs\robot-sim\python.exe`。当前环境使用 Python 3.11、MuJoCo 3.10.0、Gymnasium-Robotics 1.4.2 和 PyTorch 2.12.0+cu130。

- CPU（Core Ultra 7 255HX）负责 MuJoCo 仿真、交互、NumPy 数据处理与经验存储。
- GPU（RTX 5060 Laptop，8 GB）负责批量网络计算和反向传播。单环境和小网络可能受仿真速度限制，训练时关闭实时渲染。
- 已在环境中完成 100 步无窗口随机交互和 GPU 反向传播测试。下面的清单用于验收自己编写的项目代码。

| 顺序 | 编写内容 | 验收方法 |
|---|---|---|
| 1 | `make_env(render=False)`、`get_env_info(env)`、`get_state(obs)` | `test_env()` 观察随机运动，检查 28 维状态、4 维动作和回合重置 |
| 2 | `ReplayBuffer` | 用小容量写满后继续写，检查覆盖顺序与采样形状 |
| 3 | `Actor` | 检查动作范围、对数概率形状及梯度是否有限 |
| 4 | `Critic` | 检查两个输出均为 `(B, 1)`，两组参数独立 |
| 5 | `config.py`、`SAC` | 用一批经验完成一次更新，检查损失和目标网络变化 |
| 6 | `train.py`、日志与存档 | 短跑多个回合，确认能记录、保存和加载 |
| 7 | `evaluate.py` | 固定评估条件，与随机策略比较成功率和最终距离 |

第一步可以在 `tests/test_env.py` 写好程序入口后，从根目录运行 `python -m tests.test_env`。先确认能看见机械臂运动，再进入经验回放池模块。

