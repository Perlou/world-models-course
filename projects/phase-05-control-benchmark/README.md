# Phase 5 实战项目：连续控制统一排行榜

本目录是 Phase 5 的实战项目，建立了贯穿 Phase 5–7 的**连续控制统一评估协议与排行榜**：在完全相同的环境步数预算、相同的随机种子列表与相同的无噪评估频率下，对比随机策略、PETS（Phase 1）、PPO、SAC、MBPO，并为 Phase 6 的 Mini-Dreamer V3 与 Phase 7 的 TD-MPC2 预留统一接口。

## 文件结构

```
projects/phase-05-control-benchmark/
├── README.md                  # 本说明与实测排行榜
├── conftest.py                # pytest 导入路径配置
├── agents.py                  # PETS、PPO、SAC、MBPO 统一封装与评估工具
├── run_benchmark.py           # 三任务多种子评测与排行榜绘图主脚本
└── tests/
    └── test_benchmark.py      # 单元测试（动作范围、各算法单步训练与评估协议）
```

## 运行方式

```bash
# 单元测试
MPLCONFIGDIR=/tmp/mpl uv run pytest projects/phase-05-control-benchmark -q

# 冒烟运行
MPLCONFIGDIR=/tmp/mpl WM_QUICK=1 uv run python projects/phase-05-control-benchmark/run_benchmark.py

# 完整运行（三任务多种子全量评测）
MPLCONFIGDIR=/tmp/mpl uv run python projects/phase-05-control-benchmark/run_benchmark.py
```

## 实测排行榜

所有数字来自 `outputs/phase-05-project/results.json`（均在单机 CPU 上全量实测，括号内为首次达标步数与单种子墙上时间）：

| 算法 | `Pendulum-v1` (4k 步, 3 种子, 阈值 `-250`) | `HalfCheetah-v5` (10k 步, 2 种子, 阈值 `+200`) | `Hopper-v5` (10k 步, 2 种子, 阈值 `+200`) | 实测 UTD |
| --- | --- | --- | --- | ---: |
| Random | `-1332.4 ± 27.7`（未达标，0.0s） | `-224.3 ± 16.2`（未达标，0.3s） | `35.1 ± 13.6`（未达标，0.0s） | `0.00` |
| **PETS** | **`-237.4 ± 0.8`**（达标 `2500` 步，`417.9s`） | **`+60.7 ± 9.9`**（未达标，`651.9s`） | `+208.1 ± 25.0`（达标 `10000` 步，`298.3s`） | `0.00` |
| PPO | `-1439.3 ± 170.0`（未达标，`2.2s`） | `-168.1 ± 232.0`（未达标，`6.5s`） | **`+214.8 ± 2.3`**（达标 `10000` 步，`4.2s`） | `0.10` |
| SAC | `-334.1 ± 101.9`（未达标，`13.9s`） | `-2.2 ± 90.7`（8k 峰 `+141.3`，`46.0s`） | `+178.0 ± 40.7`（**达标 `4000` 步**，`38.2s`） | `0.96` |
| **MBPO** | `-356.6 ± 237.5`（**达标 `2000` 步**，`87.4s`） | `-139.9 ± 8.8`（未达标，`264.9s`） | `+194.0 ± 32.6`（**达标 `4000` 步**，8k 峰 **`+483.9`**，`214.3s`） | `5.76` |

## 关键发现

1. **样本效率 vs 墙上时间的经典交换**：在仅 4k–10k 步预算下，基于模型的 **MBPO**（仅 2,000 步就在 Pendulum 达标 `-207.1`，4,000 步在 Hopper 达标且 8k 步峰值达 `+483.9`）和 **PETS**（Pendulum 终点最优 `-237.4 ± 0.8`、HalfCheetah 终点最优 `+60.7 ± 9.9`）显著领先于在策略 PPO；但代价是单种子训练墙上时间高出无模型算法 1–2 个数量级（PETS `300–652s`、MBPO `87–265s` vs PPO `2.2–6.5s`、SAC `14–46s`）。
2. **多种子方差不可忽视**：MBPO 在 Pendulum 上虽在 2,000 步以 `-207.1 ± 10.4` 率先达标，但在后半程高 UTD 更新下个别种子出现回落（终点 `-356.6 ± 237.5`），凸显了「报告完整学习曲线与多种子标准差而非只报峰值」的评估纪律。

## 生成产物

- `outputs/phase-05-project/results.json`：三任务五算法的完整曲线、达标步数、UTD 与墙上时间
- `outputs/phase-05-project/leaderboard.png`：三任务「评估回报—真实环境步数」学习曲线对比图
