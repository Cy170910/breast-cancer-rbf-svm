# 基于 RBF 支持向量机的乳腺肿瘤良恶性判别

《大数据分析与挖掘》课程论文配套代码。

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `analysis2.py` | 主实验脚本：数据诊断、标准化对比、五种降维方案对比、网格搜索、10 折交叉验证、对照模型、显著性检验、全部图表生成（调用 scikit-learn） |
| `cdsvm_numpy.py` | 自编 RBF-SVM 求解器：对偶坐标下降，纯 NumPy 实现，与 sklearn 结果对照 |
| `analysis_light.py` | 轻量版：固定超参数，约 2 秒跑完，输出核心指标 |

## 环境

- Python 3.10+
- numpy、pandas、scikit-learn、matplotlib、scipy

```bash
pip install numpy pandas scikit-learn matplotlib scipy
```

## 数据

UCI Machine Learning Repository — Breast Cancer Wisconsin (Diagnostic)：
<https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic>

请将 `breast_cancer.csv`（569 行 × 30 特征 + `label` 列，0=恶性、1=良性）放在脚本同目录。

## 运行

```bash
python analysis_light.py   # 快速验证，约 2 秒
python cdsvm_numpy.py      # 自编 SVM 与 sklearn 对照
python analysis2.py        # 完整实验，生成 results2.json 与 figs/ 下的全部图
```

## 主要结果

| 指标 | 数值 |
| --- | --- |
| 5 折交叉验证准确率 | 0.9758 ± 0.0162 |
| 测试集准确率 | 0.9825 |
| 精确率 / 召回率 / F1 | 0.9861 / 0.9861 / 0.9861 |
| AUC | 0.9977 |
| 支持向量数 | 52（占训练样本 11.43%） |
| 自编实现与 sklearn 预测一致率 | 100% |
