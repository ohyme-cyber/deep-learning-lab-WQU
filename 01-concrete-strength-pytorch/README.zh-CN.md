[English](README.md) | **简体中文**

# 使用 PyTorch 预测混凝土抗压强度

根据混凝土配比与养护龄期预测其抗压强度。一个轻量化多层感知机将 5 折交叉验证预测误差**相比线性回归降低了约 50%**（RMSE 从 10.5 降至 5.2 MPa）。

| 模型 | 5 折 CV RMSE (MPa) | $R^2$ |
|---|---|---|
| 均值基线 | 16.70 ± 0.57 | 0.00 |
| 线性回归（OLS） | 10.47 ± 0.57 | 0.61 |
| 线性回归 + `log(age)` | 7.06 ± 0.25 | 0.82 |
| **MLP (PyTorch)** | **5.17 ± 0.16** | **0.90** |

![预测值与真实抗压强度对比](results/pred_vs_actual.png)

**核心技能：** Python · PyTorch · NumPy · pandas · scikit-learn · 交叉验证 · 特征工程 · 回归建模

---

## 核心发现

1. **养护龄期呈强烈非线性关系。** 混凝土强度在前 1 个月快速上升随后趋于平缓（见 `results/strength_vs_age.png`）。直线无法拟合这种饱和曲线：交叉验证中线性回归对 7 天以内的样本平均高估 13.7 MPa，对 1–3 个月的样本平均低估 8.2 MPa。
2. **单一工程特征消除大部分线性误差。** 仅向线性模型加入 `log(age)`，无需更换模型即可抹去约三分之一的误差（10.5 → 7.1 MPa）。
3. **神经网络捕捉剩余高阶配比交互。** 剩余的精度提升（7.1 → 5.2 MPa）源于各原材料之间的非线性交互作用（例如水泥增量的效果高度依赖水灰比），这类交互难以手工穷举。

## 实现方法

- **零泄漏评估**：采用 5 折交叉验证，所有预处理（特征标准化、目标值标准化、早停轮次选择）严格在各训练折内部拟合，完全不接触测试折统计量。
- **先基线后深度**：先对比均值预测器与闭式最小二乘（`np.linalg.lstsq`），清晰量化神经网络带来的真实增量。
- **训练配置**：两层隐藏层（64 与 32 单元，ReLU 激活），Adam 优化器与 32 批大小；从训练折划出 15% 验证集以 `patience=100` 执行早停并恢复最优权重。
- **正确性校验**：`tests/test_gradients.py` 手工推导了线性模型与单隐层 ReLU 网络在 MSE 损失下的梯度，并与 PyTorch Autograd 逐一核对一致。

![学习曲线](results/learning_curve.png)

## 复现方式

```bash
pip install -r requirements.txt
python data/download_data.py     # 从 UCI 下载数据集至 data/concrete.csv
python run_experiment.py         # CPU 约 1 分钟跑完并生成 results/
python tests/test_gradients.py
```

## 项目结构

```
├── data/download_data.py   # 拉取公开数据集（数据文件本身不入库）
├── src/
│   ├── data.py             # 数据加载、仅限训练折标准化、log(age) 特征
│   ├── models.py           # 闭式 OLS 与可配置 MLP
│   └── train.py            # 带早停的 Mini-batch 训练循环
├── run_experiment.py       # 全模型 5 折 CV，输出指标与图表
├── tests/test_gradients.py # 手推梯度 vs Autograd 单元测试
└── results/                # metrics.json 与图表
```

## 局限性与下一步

- 样本量较小（来自单一研究的 1,030 组配比），结论不一定直接迁移到其他水泥体系或实验室工艺。
- 梯度提升树（GBDT）是此类表格数据下一步极佳的对比基线。
- 尚未做系统化的超参数搜索，嵌套交叉验证可给出更无偏的泛化估计。

## 数据来源与致谢

- **数据**：Yeh, I. (1998). *Concrete Compressive Strength* [Dataset]. UCI Machine Learning Repository (`doi:10.24432/C5PK67`, CC BY 4.0)。
- *受深度学习课程主题启发，基于公开数据集独立实现，不含任何课程材料。*
