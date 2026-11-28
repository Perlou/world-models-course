# Phase 11 实战项目：用世界模型评估机器人策略

本目录是 Phase 11 的实战项目，系统检验「把学到的世界模型当作离线策略评估仿真器」的可信度：在 PushT 上构建包含随机策略、不同训练步数的行为克隆（BC-50/250/1000）与 Diffusion Policy（DP-150/500/1400）的 7 策略套件，在同一批初始状态上分别于真实 `gym-pusht` 与两版世界模型（仅专家演示训练 vs 混合专家+失败探索轨迹训练）内闭环评估，定量计算 **Pearson $r$、Spearman $\rho$ 与 MMRV**。

## 文件结构

```
projects/phase-11-wm-policy-evaluation/
├── README.md                  # 本说明与实测结果
├── conftest.py                # pytest 导入路径配置
├── wm_evaluator.py            # PushT 5D 状态提取、BC/DP 策略、世界模型评估器与相关性指标
├── run_wm_eval.py             # 7 策略套件双世界模型对照与散点图生成主脚本
└── tests/
    └── test_wm_evaluator.py   # 单元测试（Pearson/Spearman/MMRV 手算核对、策略与世界模型前向）
```

## 运行方式

```bash
# 单元测试
MPLCONFIGDIR=/tmp/mpl uv run pytest projects/phase-11-wm-policy-evaluation -q

# 冒烟运行
MPLCONFIGDIR=/tmp/mpl WM_QUICK=1 uv run python projects/phase-11-wm-policy-evaluation/run_wm_eval.py

# 完整运行（CPU 约 1 分钟）
MPLCONFIGDIR=/tmp/mpl uv run python projects/phase-11-wm-policy-evaluation/run_wm_eval.py
```

## 实测结果

在 20 个固定 PushT 评估回合（每回合上限 120 步，总耗时 `56.0s`，来自 `outputs/phase-11-project/results.json`）上实测：

| 策略 | 真实平均最高覆盖 $y$ | 仅演示 WM 预测 $\hat{y}_{\text{demo}}$ | 混合失败 WM 预测 $\hat{y}_{\text{mix}}$ | 真实达标率 ($\ge 0.50$) |
| --- | ---: | ---: | ---: | ---: |
| Random | `0.121` | `0.185` | `0.201` | `5.0%` |
| BC-50 | `0.121` | `0.161` | `0.202` | `10.0%` |
| BC-250 | `0.117` | `0.166` | `0.203` | `5.0%` |
| BC-1000 | `0.100` | `0.165` | `0.246` | `0.0%` |
| DP-150 | `0.186` | `0.162` | `0.203` | `15.0%` |
| DP-500 | **`0.200`** | `0.163` | `0.214` | **`15.0%`** |
| DP-1400 | `0.188` | `0.165` | `0.218` | `15.0%` |

### 排序一致性与误差汇总

| 世界模型训练数据 | Pearson $r$ | Spearman $\rho$ | MMRV（越低越好） |
| --- | ---: | ---: | ---: |
| 仅专家演示训练（`wm_demo`） | `-0.342` | `-0.357` | `0.077` |
| **混合专家 + 失败探索轨迹（`wm_mix`）** | **`-0.201`** | **`0.000`** | **`0.069`** |

## 关键发现

1. **真实环境中 Diffusion Policy 系统性优于 MSE 行为克隆**：在 20 个相同初始回合上，三个 DP 检查点均取得 `0.186–0.200` 平均最高覆盖与 `15%` 达标率，显著高于 BC 家族（`0.100–0.121`）与随机基线（`0.121`）。
2. **仅演示数据训练的世界模型对分布外策略极易产生严重乐观偏差**：`wm_demo` 把 `Random` 排在了 7 个策略的第 1 名（`0.185`），导致 Spearman 秩相关为负（`-0.357`）。加入失败探索轨迹后，`wm_mix` 在 Pearson、Spearman 与 MMRV 三项指标上均改善，并把 `DP-500 / DP-1400` 排在 `Random` 之上，但 `BC-1000` 仍钻出了轻量 MLP 模型的空子（预测 `0.246`）。
3. **方法论警示**：对比讲义 `06-world-model-as-simulator.py`（6 策略上获得 Spearman `0.886`、MMRV `0.002`）与本项目 7 策略结果可见，当待评估策略之间真实差距较小时（`0.10–0.20`），世界模型微小的乐观偏差就足以打乱排序——绝不能只看视觉重建好坏，必须在真实环境策略套件上用 Pearson/Spearman/MMRV + 置信区间校准评估器。

## 生成产物

- `outputs/phase-11-project/results.json`：7 策略真实/双世界模型完整分数与三项一致性指标
- `outputs/phase-11-project/scatter-and-ranking.png`：仅演示 WM vs 混合 WM 的真实–预测散点与排序对比图
