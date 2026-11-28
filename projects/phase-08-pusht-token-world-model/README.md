# Phase 8 实战项目：PushT 离散 Token 世界模型

本目录是 Phase 8 的实战项目，也是贯穿 Phase 8–11 的 **PushT 视觉操作统一评测第一站**：在 LeRobot PushT 人类演示数据上从零训练 $4\times 4$ FSQ Tokenizer 与 STORM 式每帧一位置因果 Transformer 世界模型，定量评估 1–10 步开环预测精度，并接入 Phase 1 的 `cem_plan` 测量真实闭环规划覆盖率与单步延迟。

## 文件结构

```
projects/phase-08-pusht-token-world-model/
├── README.md                  # 本说明与实测结果
├── conftest.py                # pytest 导入路径配置
├── pusht_token_wm.py          # PushTFSQ、PushTTokenizer、PushTTokenTransformerWM 与 CEM 规划器
├── run_pusht_token.py         # 数据检查、训练、开环预测与闭环 CEM 评估主脚本
└── tests/
    └── test_pusht_token_wm.py # 单元测试（FSQ 编解码、Tokenizer/WM 形状、CEM 规划冒烟）
```

## 运行方式

```bash
# 单元测试
MPLCONFIGDIR=/tmp/mpl uv run pytest projects/phase-08-pusht-token-world-model -q

# 冒烟运行
MPLCONFIGDIR=/tmp/mpl WM_QUICK=1 uv run python projects/phase-08-pusht-token-world-model/run_pusht_token.py

# 完整运行（CPU 约 1.5 分钟）
MPLCONFIGDIR=/tmp/mpl uv run python projects/phase-08-pusht-token-world-model/run_pusht_token.py
```

## 实测结果

在 45 条 PushT 人类演示（`frame_stride=2`，前 80% 训练、后 20% 留出评估，来自 `outputs/phase-08-project/results.json`）上实测：

- **PushT 数据规格**：画面 `96×96×3` uint8、动作范围 `[0, 512]²`、环境步数上限 `300`、共 `206` 条演示 / `25,650` 帧（均值 `124.5` 帧/回合）。
- **Tokenizer（$4\times 4$ FSQ, $N=125$，训练 `51.5s`）**：验证集重建 MSE = **`0.00201`**，PSNR = **`27.0 dB`**。
- **Token 世界模型（3 层 $D=128$，训练 `13.7s`）**：末步交叉熵 CE = `0.329`，奖励 MSE = `0.00987`。

### 开环自回归预测（9 条留出轨迹）

| 开环步数 $d$ | 1 | 2 | 3 | 5 | 8 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 解码画面像素 MSE | `0.0033` | `0.0035` | `0.0040` | `0.0043` | `0.0047` | `0.0048` |
| Token 预测准确率 | `56.2%` | `52.8%` | `48.6%` | `43.8%` | `44.4%` | `41.0%` |
| 奖励预测 MAE | `0.046` | `0.065` | `0.095` | `0.102` | `0.084` | `0.098` |

### 真实 `gym-pusht` 闭环 CEM 规划（3 回合 × 60 步）

| 指标 | 实测值 |
| --- | ---: |
| 平均最高重叠覆盖率 | `8.6%` |
| 任务成功率 | `0.0%` |
| 单步规划耗时（$H=4, N=48, I=3$） | **`54.2 ms`** |

## 关键发现

1. **瓶颈归一化对 FSQ 至关重要**：在编码器输出送入 FSQ 前加入 `GroupNorm` + `BatchNorm2d(d, affine=False)` 并配合 `MSE + 0.2·L1` 损失后，4×4 FSQ 重建 PSNR 达到 `27.0 dB`（彻底避免了未归一化时的码本单点坍塌）。
2. **离散 Token 世界模型推理快但小物体细节受限**：STORM 式每帧一位置设计使单步 48 候选 CEM 规划仅需 `54.2 ms`（约 18 Hz）；但 $4\times 4$ 离散网格对小面积蓝色推杆与精确接触边界存在量化损失，且仅凭 45 条离线专家演示学出的奖励头难以引导纯开环 CEM 完成完整推块，为 Phase 9（像素扩散模型保留细节）与 Phase 10（预训练 DINOv2 特征规划）设立了清晰基线。

## 生成产物

- `outputs/phase-08-project/results.json`：完整元信息、开环误差曲线与规划统计
- `outputs/phase-08-project/pusht-token-open-loop.png`：开环像素 MSE 与 Token 准确率衰减曲线
