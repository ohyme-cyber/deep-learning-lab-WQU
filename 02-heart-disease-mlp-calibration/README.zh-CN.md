[English](README.md) | **简体中文**

# 基于 PyTorch MLP 的心脏病诊断：概率校准与临床筛查阈值分析

在 UCI Cleveland 心脏病数据集（**303 例患者、13 项临床指标**）上使用 **5×3 重复分层交叉验证** 进行二分类风险评估。采用 `BCEWithLogitsLoss` 训练的正则化 PyTorch MLP 取得了 **0.9047 ROC-AUC** 与全场最低的概率校准误差（**Brier = 0.1220**），并支持面向医疗漏诊代价的阈值决策（**阈值 `0.19` 时敏感度达 92.09%**）。

| 模型（5×3 重复分层 CV） | ROC-AUC | PR-AUC | Brier Score ↓ | 准确率（@ 0.50） |
|---|---|---|---|---|
| 逻辑回归 | `0.9023 ± 0.0279` | `0.8967` | `0.1233` | `0.8274` |
| 随机森林 | `0.9026 ± 0.0318` | `0.8985` | `0.1267` | `0.8317` |
| **MLP (PyTorch, BCEWithLogits)** | **`0.9047 ± 0.0258`** | **`0.9021`** | **`0.1220`** | **`0.8406`** |

![ROC、PR 与概率校准曲线](results/roc_pr_calibration.png)

**核心技能：** Python · PyTorch · BCEWithLogitsLoss · 概率校准 · 重复分层交叉验证 · 代价敏感阈值选择 · 梯度校验

---

## 核心发现

1. **临床分诊中概率校准与排序能力同样重要。** 在保持领先排序性能（`0.9047` ROC-AUC、`0.9021` PR-AUC）的同时，`HeartMLP` 输出了最可靠的预测概率（`Brier = 0.1220`），避免了常见未校准模型的过度自信。
2. **阈值调优使模型匹配非对称医疗代价。** 默认 `0.50` 阈值在临床初筛中会带来过高的假阴性漏诊风险。将截断阈值下调至 **`0.19`** 可将样本外敏感度（召回率）提升至 **`92.09%`**，同时保持 `74.59%` 的总体准确率（见 `results/threshold_recall_tradeoff.png`）。
3. **采用 `BCEWithLogitsLoss` 保证数值稳定性。** 让网络直接输出原始 logits 而不在末层硬嵌 `nn.Sigmoid()`，既规避了重复 Sigmoid 导致的梯度饱和 Bug，又利用了 log-sum-exp 数值稳定性。

![临床筛查阈值权衡](results/threshold_recall_tradeoff.png)

## 实现方法

- **零泄漏折内预处理（`src/data.py`）**：`ca` 与 `thal` 中的原始 UCI 缺失标记 `?` 均在各自训练折内部执行中位数插补与标准化（`FoldPreprocessor`）。
- **重复分层交叉验证（`run_experiment.py`）**：针对 303 例小样本单次切分方差极大的特点，全部模型在 **15 组分层折（5 折 × 3 次重复）** 上评估，MLP 内部再划出分层验证集用于早停。
- **手推梯度单测（`tests/test_bce_gradients.py`）**：手工推导线性层与单隐层 ReLU 网络在 `BCEWithLogitsLoss` 下的梯度，与 PyTorch Autograd 校验一致。

## 复现方式

```bash
pip install -r ../requirements.txt
python data/download_data.py
python run_experiment.py
python tests/test_bce_gradients.py
```

## 数据来源与致谢

- **数据**：Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease* [Dataset]. UCI Machine Learning Repository (`doi:10.24432/C52P4X`, CC BY 4.0)。原始 CSV 已 gitignore。
- *受深度学习课程主题启发，基于公开数据集独立实现，不含任何课程材料或作业文件。*
