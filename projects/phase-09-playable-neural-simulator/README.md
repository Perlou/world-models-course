# Phase 9 实战项目：可玩的 PushT 扩散神经仿真器

本目录是 Phase 9 的实战项目，也是贯穿 Phase 8–11 的 **PushT 视觉操作统一评测第二站**：在 LeRobot PushT 演示数据上训练动作条件 EDM 扩散世界模型（支持噪声增强抗漂移对照），定量评测 1–50 步开环展开漂移、推杆/T 形块局部细节误差、不同去噪步数下的实时交互帧率，并接入 Phase 1 的 `cem_plan` 测量扩散世界模型用于在线规划的回报与耗时。

## 文件结构

```
projects/phase-09-playable-neural-simulator/
├── README.md                     # 本说明与实测结果
├── conftest.py                   # pytest 导入路径配置
├── neural_simulator.py           # 动作条件 EDM 扩散仿真器、噪声增强、细节指标与 CEM 规划接口
├── run_simulator.py              # 训练、50 步开环漂移对照、CPU 延迟基准与规划评测主脚本
└── tests/
    └── test_neural_simulator.py  # 单元测试（EDM 前向/采样、噪声增强、细节误差与奖励头）
```

## 运行方式

```bash
# 单元测试
MPLCONFIGDIR=/tmp/mpl uv run pytest projects/phase-09-playable-neural-simulator -q

# 冒烟运行
MPLCONFIGDIR=/tmp/mpl WM_QUICK=1 uv run python projects/phase-09-playable-neural-simulator/run_simulator.py

# 完整运行（CPU 约 10 分钟）
MPLCONFIGDIR=/tmp/mpl uv run python projects/phase-09-playable-neural-simulator/run_simulator.py
```

## 实测结果

在 45 条 PushT 32×32 RGB 人类演示（36 训练 / 9 测试，各训练 700 步，总耗时 `613.4s`，来自 `outputs/phase-09-project/results.json`）上实测：

### 1. 开环自回归漂移对比（噪声增强 vs 无增强对照，PSNR dB）

| 开环步数 $d$ | 1 | 5 | 10 | 20 | 50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 噪声增强 EDM（$\sigma_c=0.10$） | `30.61` | `27.03` | **`25.22`** | `23.77` | **`25.77`** |
| 无增强 EDM 对照 | **`31.66`** | **`27.88`** | `24.71` | `24.24` | `25.57` |

- **局部细节误差（1 步预测）**：推杆蓝点 L1 = **`0.1608`**，T 形块前景区域 L1 = **`0.0490`**。

### 2. 单帧实时交互延迟（本机 CPU，`batch=1`）

| 去噪步数 $N$ | 单帧耗时 (ms) | 实时交互帧率 (FPS) |
| ---: | ---: | ---: |
| 1 步 | **`6.31 ms`** | **`158.4 FPS`** |
| 2 步 | `11.03 ms` | `90.7 FPS` |
| 3 步 | `16.76 ms` | `59.6 FPS` |
| 5 步 | `23.78 ms` | `42.0 FPS` |

### 3. 接入 CEM 规划基准（真实 `gym-pusht`，$N=1$ 步去噪）

- 平均累计回报：**`3.641`**
- 单步规划耗时：**`863.8 ms`**（对照 Phase 8 Token 世界模型的 `54.2 ms/步` 慢 `15.9×`）

## 关键发现

1. **像素扩散保细节，噪声增强稳中远期**：相比 Phase 8 的 $4\times 4$ 离散 Token（重建上限 `27.0 dB`），32×32 像素扩散单步预测即达 `30.6–31.7 dB`；加入上下文噪声增强虽让极短期（1–5 步）略降 ~0.9 dB，但在 10 步与 50 步长展开上反超无增强对照。
2. **交互生成够实时，但在线多候选搜索偏慢**：单帧交互（`batch=1`）在 CPU 上 3 步去噪可达 `59.6 FPS`；但接入 CEM 每步需展开 `N_cand × H × I` 帧，单步规划耗时升至 `863.8 ms`——这直接引出 Phase 10「抛弃像素重建、在预训练特征空间规划」的 JEPA 路线。

## 生成产物

- `outputs/phase-09-project/results.json`：完整开环 PSNR、细节误差、延迟与规划指标
- `outputs/phase-09-project/drift-and-latency.png`：开环漂移曲线与去噪步数–延迟柱状图
- `outputs/phase-09-project/rollout-strip.png`：PushT 真实帧 vs 扩散自回归展开对比图带
