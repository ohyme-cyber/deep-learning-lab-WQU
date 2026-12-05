[English](README.md) | **简体中文**

# Deep Learning Foundations 个人项目集（WQU 学习路线）

个人深度学习工程作品集，参照 **WorldQuant University (WQU) Deep Learning Fundamentals Lab** 公开课程大纲独立实现（完整课程包含 2 个 Unit、共 12 个 PyTorch 实战项目：Unit 1 聚焦神经网络核心原理、优化与正则化，Unit 2 聚焦 CNN 与计算机视觉/序列基础）。

> **当前进度：** 已完成并验证 `3 / 12` 个项目（`Unit 1 — Projects 01–03`），其余项目将随学习进度陆续补充。

## 课程路线图与项目列表

### Unit 1：神经网络、反向传播与正则化

| # | 项目 | 状态 | 公开 UCI 数据集与实测核心结果 |
|---|---|---|---|
| 01 | [混凝土抗压强度预测（PyTorch MLP）](01-concrete-strength-pytorch/README.zh-CN.md) | **已完成** | 1,030 组配比；5 折 CV **RMSE 5.17 ± 0.16 MPa**（$R^2 = 0.90$，线性基线 10.47）+ Autograd 梯度单测 |
| 02 | [心脏病诊断、概率校准与临床阈值](02-heart-disease-mlp-calibration/README.zh-CN.md) | **已完成** | 303 例患者；5×3 重复分层 CV **0.9047 ROC-AUC**、**0.1220 Brier**、**阈值 0.19 下召回率 92.09%** |
| 03 | [酵母蛋白亚细胞定位正则化消融](03-yeast-protein-regularization/README.zh-CN.md) | **已完成** | 1,484 条样本（10 类，93:1 极度不平衡）；`Dropout + L2 + EarlyStop` 提升 CV 准确率 **+7.4 个百分点**（`52.22% → 59.57%`） |
| 04–06 | Projects 04–06 *(优化器、深层网络与应用架构)* | 计划中 | BatchNorm、学习率调度与定制化损失函数对比实验 |

### Unit 2：卷积神经网络与领域应用

| # | 项目 | 状态 | 课程主题方向 |
|---|---|---|---|
| 07–12 | Projects 07–12 *(CNN、迁移学习、CV 与序列基础)* | 计划中 | PyTorch CNN、数据增强、迁移学习与文本/序列建模 |

## 合规与免责声明

- **独立实现声明**：本仓库为受 WQU Deep Learning Fundamentals Lab 公开大纲启发的个人独立学习与工程作品集，**与 WorldQuant University 无官方隶属或背书关系**，且**不包含任何**课程原版 Notebook、作业提交答案或课程打包数据。
- **纯公开数据源**：全部数据集通过各子项目 `data/download_data.py` 直接从 UCI Machine Learning Repository 官方公开链接下载，并通过 `.gitignore` 排除。
