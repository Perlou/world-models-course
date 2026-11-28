# Phase 10 实战项目：PushT JEPA 规划器（DINO-WM 精简复现）

本目录是 Phase 10 的实战项目，也是贯穿 Phase 8–11 的 **PushT 视觉操作统一评测第三站**：使用本地离线缓存的真实预训练视觉编码器 **DINOv2 ViT-S/14**（冻结权重，无需像素重建），仅训练一个轻量动作条件帧级因果 Transformer 预测器，并在特征空间中接入 Phase 1 的 `cem_plan` 执行目标图像条件规划。

## 文件结构

```
projects/phase-10-jepa-planner/
├── README.md                  # 本说明与实测结果
├── conftest.py                # pytest 导入路径配置
├── jepa_planner.py            # 离线 DINOv2 加载、DINOWMPredictor 与特征空间 CEM 规划器
├── run_jepa_planner.py        # 特征缓存、预测器训练、开环 ρ 评估与 PushT 闭环规划主脚本
└── tests/
    └── test_jepa_planner.py   # 单元测试（帧级因果掩码、残差零初始化、rollout、代价与规划冒烟）
```

## 运行方式

```bash
# 单元测试
MPLCONFIGDIR=/tmp/mpl uv run pytest projects/phase-10-jepa-planner -q

# 冒烟运行
MPLCONFIGDIR=/tmp/mpl WM_QUICK=1 uv run python projects/phase-10-jepa-planner/run_jepa_planner.py

# 完整运行（CPU 约 1.3 分钟，复用缓存 DINOv2 特征）
MPLCONFIGDIR=/tmp/mpl uv run python projects/phase-10-jepa-planner/run_jepa_planner.py
```

## 实测结果

基于本地离线 DINOv2 ViT-S/14（`112×112` → `64×384` 空间补丁特征，36 条 PushT 回合，`frame_skip=4`，`ctx_len=3`，预测器训练 500 步，总耗时 **`79.9s`**，来自 `outputs/phase-10-project/results.json`）：

- **效率**：DINOv2 特征预计算仅 **`7.0s`**（一次性落盘缓存），预测器训练 **`68.8s`**（末段特征 MSE `0.2820`）。

### 1. 特征空间开环预测诊断（留出测试回合）

| 开环步数 $H$（每步跳 4 帧） | 预测 MSE $e_{\text{model}}$ | 原样复制 $e_{\text{copy}}$ | 相对误差 $\rho = e_{\text{model}} / e_{\text{copy}}$ | 余弦相似度 |
| ---: | ---: | ---: | ---: | ---: |
| 1 步（4 环境步） | `0.3778` | `0.4428` | **`0.853`** | `0.9626` |
| 5 步（20 环境步） | `0.7020` | `0.9125` | **`0.769`** | `0.9289` |
| 10 步（40 环境步） | `0.8878` | `1.1709` | **`0.758`** | `0.9106` |
| 15 步（60 环境步） | `1.0214` | `1.2874` | **`0.793`** | `0.8980` |

### 2. 真实 `gym-pusht` 目标图像条件 CEM 规划（6 个可达任务，$H=3, S=24, I=3$）

| 指标 | 实测值 |
| --- | ---: |
| 单次规划耗时（CPU） | **`263.8 ms`**（比 Phase 9 像素扩散 `863.8 ms` 快 `3.3×`） |
| 初始均距 → 终点均距 | `157.9 px` → `213.1 px` |
| 到达成功率（$< 45\,\text{px}$） | `0/6`（`0.0%`） |

## 关键发现

1. **特征预计算显著压低训练成本**：冻住 DINOv2 并提前缓存补丁特征后，整个世界模型训练只需 `68.8s`，比 Phase 9 像素扩散训练快约 `4×`，且 1–15 步开环预测相对原样复制误差比 $\rho$ 全程稳定低于 `0.86`（余弦相似度维持在 `0.898–0.963`）。
2. **仅专家轨迹离线训练导致动作因果信号不足**：在只用 36 条人类演示（缺乏主动随机探索覆盖）训练的轻量预测器上，动作打乱测试（`06` 节）显示打乱/真实误差比仅 `1.01–1.02×`，且真实 − 想象代价存在 `+0.081` 乐观落差，因此闭环 CEM 在 6 个目标到达任务上尚未成功——这与 DINO-WM 论文需要大量随机/探索轨迹来覆盖动作因果效应的结论完全一致，也为 Phase 12 毕业项目的多种子对比与消融提供了精确起点。

## 生成产物

- `outputs/phase-10-project/results.json`：完整开环 $\rho$/余弦相似度、规划耗时与到达距离记录
- `outputs/phase-10-project/jepa-planner-summary.png`：开环相对误差 $\rho$ 曲线与规划前后距离柱状图
