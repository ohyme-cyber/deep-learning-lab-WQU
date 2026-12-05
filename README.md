**English** | [简体中文](README.zh-CN.md)

# Deep Learning Foundations Portfolio (WQU Track)

Personal deep learning engineering portfolio tracking independent PyTorch implementations inspired by the **WorldQuant University (WQU) Deep Learning Fundamentals Lab** curriculum (12 projects across 2 progressive units: core neural networks & optimization in Unit 1, followed by CNNs and vision/sequence foundations in Unit 2).

> **Status:** `3 / 12` projects completed and verified (`Unit 1 — Projects 01–03`). Remaining Unit 1 & Unit 2 projects will be added sequentially.

## Curriculum Roadmap & Projects

### Unit 1: Neural Networks, Backpropagation & Regularization

| # | Project | Status | Public UCI Dataset & Key Verified Result |
|---|---|---|---|
| 01 | [Concrete Compressive Strength (PyTorch MLP)](01-concrete-strength-pytorch/README.md) | **Done** | 1,030 mixes; 5-fold CV **RMSE 5.17 ± 0.16 MPa** ($R^2 = 0.90$, vs 10.47 linear) + autograd gradient tests |
| 02 | [Heart Disease Diagnosis & Calibration](02-heart-disease-mlp-calibration/README.md) | **Done** | 303 patients; 5×3 Repeated Stratified CV **0.9047 ROC-AUC**, **0.1220 Brier**, **92.09% recall @ t=0.19** |
| 03 | [Protein Localization Regularization](03-yeast-protein-regularization/README.md) | **Done** | 1,484 proteins (10 classes, 93:1 imbalance); Dropout + L2 + EarlyStop lifts CV accuracy **+7.4 pts** (`52.22% → 59.57%`) |
| 04–06 | Projects 04–06 *(Optimization, Deeper MLPs & Applied Architectures)* | Planned | BatchNorm, LR scheduling, custom loss/architecture benchmarks on public datasets |

### Unit 2: Convolutional Neural Networks & Domain Applications

| # | Project | Status | Curriculum Scope |
|---|---|---|---|
| 07–12 | Projects 07–12 *(CNNs, Transfer Learning, CV & Sequence Foundations)* | Planned | PyTorch CNNs, data augmentation, transfer learning, and NLP/sequence modeling |

## Compliance & Disclaimer

- **Independent Implementation**: This is an independent personal study & portfolio repository inspired by the public WQU Deep Learning Fundamentals Lab syllabus. It is **not affiliated with or endorsed by WorldQuant University**, and contains **zero** proprietary course notebooks, graded submissions, or WQU-packaged datasets.
- **Public Data Only**: Datasets are fetched directly from official UCI Machine Learning Repository endpoints via each subproject's `data/download_data.py` and excluded via `.gitignore`.
