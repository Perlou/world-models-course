# Phase 6 实战项目：Mini-Dreamer V3（连续控制排行榜接入）

本目录是 Phase 6 的实战项目，将 Dreamer V3 的核心组件（类别隐变量 RSSM + unimix + straight-through、KL balancing + free bits、symlog + Two-Hot 奖励/价值头、分位数回报归一化、Critic EMA 正则与批量隐空间想象 Actor-Critic）整理为独立可复用的模块化库，并按 Phase 5 统一的连续控制排行榜协议在 `Pendulum-v1`、`HalfCheetah-v5` 与 `Hopper-v5` 上实测回报、单步决策延迟与训练耗时。

## 文件结构

```
projects/phase-06-mini-dreamer/
├── README.md                  # 本说明与实测结果
├── conftest.py                # pytest 导入路径配置
├── dreamer_v3.py              # CategoricalRSSM、TwoHotHead、ReturnNorm 与 MiniDreamerV3 智能体
├── run_mini_dreamer.py        # 排行榜三任务多种子训练、评估与曲线生成脚本
└── tests/
    └── test_dreamer_v3.py     # 单元测试（Two-Hot 编解码、类别 RSSM、想象形状与单步更新）
```

## 运行方式

```bash
# 单元测试
MPLCONFIGDIR=/tmp/mpl uv run pytest projects/phase-06-mini-dreamer -q

# 冒烟运行
MPLCONFIGDIR=/tmp/mpl WM_QUICK=1 uv run python projects/phase-06-mini-dreamer/run_mini_dreamer.py

# 完整运行（CPU 约 35 分钟，三任务多种子）
MPLCONFIGDIR=/tmp/mpl uv run python projects/phase-06-mini-dreamer/run_mini_dreamer.py
```

## 实测结果

在单机 CPU 上按 Phase 5 统一协议实测（`outputs/phase-06-project/results.json`）：

| 任务 | 环境步预算 | 种子数 | Mini-Dreamer V3 终点回报 | 学习曲线演变 | 单步决策耗时 | 单种子用时 |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| `Pendulum-v1` | 4,000 | 3 | `-1408.2 ± 0.1` | `-1435.1 → -1408.2` | **`0.40 ms`** | `124.5s` |
| `HalfCheetah-v5` | 10,000 | 2 | `-543.8 ± 57.3` | `-384.8 → -543.8` | **`0.42 ms`** | `398.8s` |
| `Hopper-v5` | 10,000 | 2 | **`+165.4 ± 2.2`** | `85.6 → 109.1 → 161.3 → 165.4` | **`0.40 ms`** | `399.7s` |

## 关键发现

1. **决策速度实现数量级飞跃**：摊销后的 Actor 在三任务上单步决策均仅 **`0.40–0.42 ms`**（超过 2,400 Hz），比 Phase 3 的 PlaNet 隐空间 CEM 快数百倍。
2. **Hopper-v5 上展现稳定攀升**：在 10,000 步内回报从 `85.6` 稳步上升至 `165.4 ± 2.2`（种子间标准差仅 `2.2`，显著高于随机策略 `35.1`）。
3. **REINFORCE vs 路径梯度（Pathwise）在小预算连续控制上的关键取舍**：Dreamer V3 为统一离散/连续动作默认采用 REINFORCE 策略梯度；但在仅 4k–10k 步 CPU 小预算的连续控制上（`Pendulum-v1`、`HalfCheetah-v5`），高方差的 REINFORCE 尚未追平路径梯度——讲义 `09-dreamer-v3-agent.py` 的直接消融证实，在同一模型上仅将连续 Actor 切换为沿模型反传（Pathwise），`Pendulum-v1` 回报即可从 `-1454.9` 跃升至 **`-193.7`**。

## 生成产物

- `outputs/phase-06-project/results.json`：三任务多种子学习曲线、决策延迟与耗时记录
- `outputs/phase-06-project/leaderboard-with-dreamer.png`：含 Dreamer V3 的连续控制学习曲线图
