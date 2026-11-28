# Phase 7 实战项目：无解码器隐空间规划（TD-MPC2 统一排行榜 + MuZero 井字棋）

本项目是 Phase 7（MuZero 与 TD-MPC2——不重构观测的世界模型）的收官实战项目，包含两大交付物：
1. **精简版 TD-MPC2 接入 Phase 5–7 连续控制统一排行榜**：实现 SimNorm（$L=8, V=8$）、5-Q 集成（随机抽 2 取小）、101 桶 symlog two-hot 离散回归与带策略先验的 MPPI 规划器，在完全相同的环境、步数预算与随机种子协议下与 Random / PETS / PPO / SAC / MBPO / Dreamer V3 正面对比；
2. **MuZero 井字棋**：不给棋盘规则、仅在学到的隐空间动力学中运行 MCTS 自我对弈的端到端交付物。

---

## 一、项目结构与运行方式

- [tdmpc2_core.py](./tdmpc2_core.py)：`MiniTDMPC2` 模型与 `run_tdmpc2_on_benchmark()` 统一排行榜执行器
- [muzero_tictactoe.py](./muzero_tictactoe.py)：无规则隐空间 MCTS + 井字棋自弈训练与评测
- [run_tdmpc2_project.py](./run_tdmpc2_project.py)：主入口，运行三任务连续控制排行榜与 MuZero 井字棋，并合并绘制 Phase 5–7 全家福曲线图
- [tests/test_tdmpc2.py](./tests/test_tdmpc2.py)：单元测试（SimNorm、two-hot、MPPI 规划、MuZero 前向与自弈）

```bash
# 运行单元测试
MPLCONFIGDIR=/tmp/mpl uv run pytest projects/phase-07-tdmpc2-control/ -q

# 快速冒烟模式
WM_QUICK=1 MPLCONFIGDIR=/tmp/mpl uv run python projects/phase-07-tdmpc2-control/run_tdmpc2_project.py

# 全量运行（Pendulum 3 种子 + HalfCheetah 2 种子 + Hopper 2 种子 + MuZero 井字棋）
MPLCONFIGDIR=/tmp/mpl uv run python projects/phase-07-tdmpc2-control/run_tdmpc2_project.py
```

---

## 二、本机 CPU 全量实测结果

### 1. Phase 5–7 连续控制统一排行榜（完整收官版）

| 算法 | 类型 | `Pendulum-v1` (4k 步, 3 种子) | `HalfCheetah-v5` (10k 步, 2 种子) | `Hopper-v5` (10k 步, 2 种子) | 单步决策耗时 / 单种子墙上时间 |
| --- | --- | --- | --- | --- | --- |
| 随机策略 | 参考线 | `-1332.4 ± 27.7` | `-224.3 ± 16.2` | `+35.1 ± 13.6` | `0.0–0.3s` |
| PETS | 规划（概率集成） | `-237.4 ± 0.8`（2,500 步达标） | `+60.7 ± 9.9` | `+208.1 ± 25.0`（10k 步达标） | `298–652s` |
| PPO | 无模型在策略 | `-1439.3 ± 170.0` | `-168.1 ± 232.0` | **`+214.8 ± 2.3`**（10k 步达标） | `2.2–6.5s` |
| SAC | 无模型离策略 | `-334.1 ± 101.9` | `-2.2 ± 90.7`（8k 峰 `+141.3`） | `+178.0 ± 40.7`（4,000 步达标） | `13.9–46.0s` |
| MBPO | 后台生成数据 | `-356.6 ± 237.5`（2,000 步达标） | `-139.9 ± 8.8` | `+194.0 ± 32.6`（4k 达标，8k 峰 `+483.9`） | `87–265s` |
| Dreamer V3 | 想象 actor-critic | `-1408.2 ± 0.1` | `-543.8 ± 57.3` | `+165.4 ± 2.2` | `0.40 ms` / `125–400s` |
| **TD-MPC2** | 隐空间 MPPI + 策略先验 | **`-218.1 ± 24.0`**（3,500 步达标，峰 `-205.2`） | **`+356.3 ± 25.7`**（**6,000 步达标**，8k 峰 **`+370.5`**） | `+127.5 ± 27.9`（6k 达标，6k 峰 `+433.6`） | **`26.3–28.3 ms`** / `388–545s` |

### 2. 核心发现

1. **连续控制小样本王者**：TD-MPC2 在 `Pendulum-v1`（`-218.1`）和 `HalfCheetah-v5`（`+356.3`，全榜唯一在 10k 步内跨过达标阈值且领先第二名近 300 分）上均取得全榜第一，充分验证了“无解码器任务导向隐模型 + SimNorm + 5-Q 集成 + 短视野 MPPI”的威力。
2. **用计算换样本的工程账**：TD-MPC2 单步 MPPI 规划耗时 `26.3–28.3 ms`（单种子总耗时 `388–545s`），远高于纯策略前向的 Dreamer V3（`0.40 ms/步`）与 SAC/PPO，部署到高频控制场景时可结合 09 节的视野/策略权衡按延迟预算裁剪。
3. **附带交付物 MuZero 井字棋**：160 盘无规则隐空间自弈（28 次模拟/步）后，对随机对手 40 盘实测 **胜 `47.5%` ｜ 和 `7.5%` ｜ 负 `45.0%`**，呈现正向学习信号，同时也展示了从零同时学规则和价值相比已知规则 AlphaZero 更高的样本需求。

---

## 三、产出文件

- `outputs/phase-07-project/results.json`：TD-MPC2 三任务学习曲线与 MuZero 井字棋原始数据
- `outputs/phase-07-project/leaderboard-full-p5-p7.png`：Phase 5–7 全部七种算法全家福对比曲线
- `outputs/phase-07-project/run.log`：完整运行日志
