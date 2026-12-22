# -*- coding: utf-8 -*-
"""
轻量版实验脚本：只保留主干，几秒跑完，适合在 PyCharm 里反复运行调试。
对应论文 2.3~5.3 节的核心结论（不含网格搜索、显著性检验、各类曲线图）。

依赖：numpy pandas scikit-learn（不需要 matplotlib）
用法：把 breast_cancer.csv 放在同目录，直接运行。
"""
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score)

RANDOM_STATE = 42

# 1. 读数据
df = pd.read_csv("breast_cancer.csv")
X = df.drop(columns=["label"]).values
y = df["label"].values
print("样本 %d 例，特征 %d 个，恶性 %d / 良性 %d"
      % (len(y), X.shape[1], (y == 0).sum(), (y == 1).sum()))

# 2. 分层划分 8:2
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print("训练 %d / 测试 %d" % (len(ytr), len(yte)))

# 3. 标准化 + RBF-SVM（固定参数，结果来自网格搜索 C=10, gamma=0.01）
pipe = Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="rbf", C=10, gamma=0.01))])

# 4. 训练集内 5 折交叉验证
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = cross_val_score(pipe, Xtr, ytr, cv=cv5, scoring="accuracy", n_jobs=1)
print("5 折 CV 准确率: %.4f ± %.4f  %s" % (cv_scores.mean(), cv_scores.std(),
                                        np.round(cv_scores, 4)))

# 5. 拟合并在测试集评估
t0 = time.time()
pipe.fit(Xtr, ytr)
print("训练耗时: %.3f s" % (time.time() - t0))

pred = pipe.predict(Xte)
score = pipe.decision_function(Xte)   # 决策值，算 AUC 用，比 predict_proba 快且不需要 Platt 校准
print("测试准确率: %.4f" % accuracy_score(yte, pred))
print("精确率: %.4f  召回率: %.4f  F1: %.4f"
      % (precision_score(yte, pred), recall_score(yte, pred), f1_score(yte, pred)))
print("AUC: %.4f" % roc_auc_score(yte, score))
print("混淆矩阵（行=真实，列=预测）:\n", confusion_matrix(yte, pred))

# 6. 与自编实现对照（可选，需同目录有 cdsvm_numpy.py）
try:
    from cdsvm_numpy import MySVM
    sc = StandardScaler().fit(Xtr)
    my = MySVM(C=10, gamma=0.01).fit(sc.transform(Xtr), ytr)
    my_pred = my.predict(sc.transform(Xte))
    print("自编 SVM 测试准确率: %.4f，与 sklearn 一致率: %.2f%%"
          % (accuracy_score(yte, my_pred), 100.0 * (my_pred == pred).mean()))
except ImportError:
    print("（未找到 cdsvm_numpy.py，跳过自编实现对照）")
