# -*- coding: utf-8 -*-
"""
自编 RBF-SVM（纯 NumPy，不依赖 sklearn 的 SVM）
对应论文 4.5 节：与 sklearn 的 SVC 对照

思路：求解 SVM 对偶问题
    min_a  0.5 * a' Q a - 1' a
    s.t.   0 <= a_i <= C,  Q_ij = y_i y_j K(x_i, x_j)
方法：坐标下降，每次只更新一个 a_i，闭式解 a_i <- clip(a_i - G_i / K_ii, 0, C)
      用增量方式维护 f = Q a，避免每轮重算核矩阵乘法
用法：python cdsvm_numpy.py   （需同目录有 breast_cancer.csv）
"""
import numpy as np
import pandas as pd


def rbf_kernel(A, B, gamma):
    """RBF 核矩阵：K(x,z) = exp(-gamma * ||x-z||^2)，用广播一次性算完"""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2.0 * A @ B.T
    return np.exp(-gamma * np.maximum(d, 0.0))


class MySVM:
    """自编 RBF-SVM：min 0.5*a'Qa - 1'a, 0<=a<=C，对偶坐标下降求解"""

    def __init__(self, C=10.0, gamma=0.01, tol=1e-3, max_iter=300, seed=0):
        self.C, self.gamma, self.tol, self.max_iter, self.seed = C, gamma, tol, max_iter, seed

    def fit(self, Xd, yd):
        Xd = np.asarray(Xd, float)
        yv = np.where(np.asarray(yd) == 1, 1.0, -1.0)   # 标签映射到 +1 / -1
        m = len(yv)
        self.X_, self.y_ = Xd, yv
        K = rbf_kernel(Xd, Xd, self.gamma)
        diag = np.diag(K).copy()                        # Q_ii = K_ii
        a = np.zeros(m)
        f = np.zeros(m)                                 # f = Q a
        rng = np.random.RandomState(self.seed)
        it, pg_max = 0, np.inf
        while it < self.max_iter:
            it += 1
            pg_max = 0.0
            for i in rng.permutation(m):                # 随机顺序遍历，避免系统偏置
                G = yv[i] * f[i] - 1.0                  # 第 i 个分量梯度
                # 沿可行方向取负梯度的投影（KKT 违反量）
                if a[i] <= 0:
                    PG = min(G, 0.0)
                elif a[i] >= self.C:
                    PG = max(G, 0.0)
                else:
                    PG = G
                pg_max = max(pg_max, abs(PG))
                if abs(PG) > self.tol:
                    a_old = a[i]
                    a[i] = min(max(a[i] - G / diag[i], 0.0), self.C)
                    f += (a[i] - a_old) * yv[i] * K[:, i]   # 增量更新 f，O(n) 而非 O(n^2)
            if pg_max <= self.tol:                      # 最大 KKT 违反量足够小即收敛
                break
        # 偏置 b：由落在 (0, C) 区间的自由支持向量取均值
        free = (a > 1e-8) & (a < self.C - 1e-8)
        self.b_ = float(np.mean(yv[free] - f[free])) if free.any() else 0.0
        self.alpha_, self.iters_, self.K_ = a, it, K
        self.support_ = np.where(a > 1e-8)[0]
        return self

    def decision_function(self, Xt):
        Kt = rbf_kernel(np.asarray(Xt, float), self.X_, self.gamma)
        return Kt @ (self.alpha_ * self.y_) + self.b_

    def predict(self, Xt):
        return (self.decision_function(Xt) > 0).astype(int)


def main():
    df = pd.read_csv("breast_cancer.csv")
    X = df.drop(columns=["label"]).values
    y = df["label"].values

    # 分层划分 8:2（若不想依赖 sklearn，可用固定的随机种子自行切分）
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    sc = StandardScaler().fit(Xtr)          # 标准化只用训练集拟合
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

    import time
    t0 = time.time()
    m = MySVM(C=10, gamma=0.01).fit(Xtr_s, ytr)
    t_fit = time.time() - t0

    ptr, pte = m.predict(Xtr_s), m.predict(Xte_s)
    acc_tr = (ptr == ytr).mean()
    acc_te = (pte == yte).mean()
    print("迭代轮数: %d" % m.iters_)
    print("支持向量: %d (%.2f%%)" % (len(m.support_), 100.0 * len(m.support_) / len(ytr)))
    print("训练准确率: %.4f  |  测试准确率: %.4f" % (acc_tr, acc_te))
    print("训练耗时: %.3f s" % t_fit)

    # 与 sklearn 对照（可不装 sklearn，注释掉即可）
    try:
        from sklearn.svm import SVC
        sk = SVC(kernel="rbf", C=10, gamma=0.01).fit(Xtr_s, ytr)
        p_sk = sk.predict(Xte_s)
        print("sklearn 测试准确率: %.4f" % (p_sk == yte).mean())
        print("与 sklearn 预测一致率: %.2f%%" % (100.0 * (p_sk == pte).mean()))
        print("sklearn 支持向量数: %d" % len(sk.support_))
    except ImportError:
        pass


if __name__ == "__main__":
    main()
