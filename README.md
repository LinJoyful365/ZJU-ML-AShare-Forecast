# ZJU-ML-AShare-Forecast

浙江大学《人工智能与机器学习》课程大作业：**A 股次日收盘价预测与七维系统消融实证研究**。

## 分支说明

- **`v1-initial`**：初版代码、12 模型基线对比与初版程序报告存档。
- **`v2-submission`**（当前版本）：在保持 Mo 平台帕累托最优部署模型 `V5`（`main.py` + `results/stock.npy`，Mo 盲测 MAPE **2.08%** / MAE **0.5841** / 0 秒）不变的前提下，新增 **20 模型全谱系对比**与**七维系统消融实验（150+ 受控配置、10 张矢量分析图）**，并全面更新了程序报告（`程序报告.tex` / `程序报告.pdf`）。

## 模型拓展与可解释性分析

[拓展实验](拓展实验/README.md) 收录第四组员的 V11 复现、V13 至 V19 模型实验、8 次 Mo 临时自测及九个模型的可解释性分析。V19 在八折滚动验证中的 MAPE 为 1.8323%，Mo 自测为 2.09%，高于 V5 的 2.08%。根目录继续使用 V5。

## 七维系统消融实验总览（全部严格基于官方 `train_data.npy`）

| 消融维度 | 核心实验内容 | 关键实证发现 |
|---|---|---|
| **轴 0：数据诊断与计量检验** | 未复权除权点检测、ADF、Ljung-Box、方差比 | 检出 3 处除权暴跌（最高 `-49.44%`）；普通窗口（`\|r_t\| <= 9%`）Ljung-Box `p >= 0.14`，不可拒绝白噪声 |
| **轴 1：数据表示与归一化** | RawPrice / GlobalMinMax / RevIN / 收益率（截断前后） | 官方模板 `GlobalMinMax([0,300])` 在深度模型上崩盘（MAPE `28.5%~76.9%`），截断收益率空间最优 |
| **轴 2：损失函数与指标对齐** | MSE / Huber / SmoothL1 / MAE / Direct MAPE | 全部 5 类模型族上 L1/SmoothL1/MAPE 一致优于 L2，但仍无法突破 V5 下界 |
| **轴 3：历史回看窗口长度** | `k ∈ {1, 2, 3, 5, 7, 10, 13}` 日收益率 | 有效信号高度集中于近 1–3 日（Transformer 在 `k=3` 达最优 `1.8555%`），印证 V5 特征设计 |
| **轴 4：V5 组件与二维敏感性** | 组件逐步叠加 + `τ_jump×m_J`、`τ_swing×m_S` 网格 | 收缩正则化将胜率提至 7/8 折且显著降低跨折方差；2D 热力图呈宽广平坦低误差高原 |
| **轴 5：深度结构与容量缩放** | 补齐 ARIMA/ETS/MLP/DLinear/NLinear/CNN1D；容量曲线；注意力热力图 | Transformer 从 1.5k 扩容至 34k 参数误差单调上升；单头 + Last Pooling 更抗噪 |
| **轴 6：集成与状态路由策略** | EqualMean / Median / InvMAPE / NNLS & Ridge Stacking / HardRoute / SoftGate | **NNLS Stacking 自动分配 68.12% 权重给 V5**；按状态路由（V12 / SoftGate）显著优于全局平均 |
| **轴 7：验证范式与统计显著性** | 随机打乱泄露审计、扩展 vs 滑窗、除权敏感性、Diebold-Mariano (HAC) 检验 | 随机打乱令 `RF_RawPrice` MAPE 从 `44.90%` 虚降至 `2.51%`；仅 V5（`p=0.0147`）与 V12（`p=0.0166`）显著优于末日价，V12 vs V5 不显著（`p=0.5624`） |

## 复现方式

```bash
# 1. 运行原有 12 模型基准对比
python -B 本地实验/compare.py

# 2. 运行七维并行消融实验（输出至 本地实验/ablations/）
python -B 本地实验/ablation_suite.py

# 3. 生成全部 10 张报告矢量图（输出至 report_figs/）
python -B 本地实验/plot_ablations.py

# 4. 编译最新版程序报告
xelatex 程序报告.tex && xelatex 程序报告.tex
```
