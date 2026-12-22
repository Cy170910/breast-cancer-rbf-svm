# -*- coding: utf-8 -*-
"""乳腺癌良恶性判别（主模型：RBF-SVM）——完整实验与图表"""
import json, os, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import (train_test_split, StratifiedKFold, cross_validate,
                                     GridSearchCV, learning_curve, validation_curve, cross_val_predict)
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.inspection import permutation_importance  # 5.7 节已删除，此导入仅为兼容旧代码
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, average_precision_score)
from scipy import stats

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 330
plt.rcParams["font.size"] = 10.5

BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, "figs")
os.makedirs(FIG, exist_ok=True)
R = {}

df = pd.read_csv(r"C:\Users\cy\Desktop\breast_cancer.csv")
X = df.drop(columns=["label"]).astype(float); y = df["label"].astype(int)
FEATS = list(X.columns)
R["n_samples"], R["n_features"] = int(df.shape[0]), int(X.shape[1])
R["missing_total"] = int(df.isna().sum().sum())
R["dup_rows"] = int(df.duplicated().sum())
vc = y.value_counts().sort_index()
R["label_counts"] = {str(k): int(v) for k, v in vc.items()}
R["label_ratio"] = [round(float(vc[0] / len(y)), 4), round(float(vc[1] / len(y)), 4)]

desc = X.describe().T
R["desc"] = {c: {"mean": round(float(desc.loc[c, "mean"]), 3), "std": round(float(desc.loc[c, "std"]), 3),
                 "min": round(float(desc.loc[c, "min"]), 3), "max": round(float(desc.loc[c, "max"]), 3)}
             for c in FEATS}

out_cnt = {}
for c in FEATS:
    q1, q3 = X[c].quantile([0.25, 0.75]); iqr = q3 - q1
    out_cnt[c] = int(((X[c] < q1 - 1.5 * iqr) | (X[c] > q3 + 1.5 * iqr)).sum())
R["outlier_total"] = int(sum(out_cnt.values()))
R["outlier_max"] = int(max(out_cnt.values()))
R["outlier_top"] = dict(sorted(out_cnt.items(), key=lambda kv: -kv[1])[:6])
q1 = X.quantile(0.25); q3 = X.quantile(0.75); iqr = q3 - q1
mask = (X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)
R["rows_with_outlier"] = int(mask.any(axis=1).sum())
R["outlier_by_class"] = {str(k): [int(mask.loc[y == k].any(axis=1).sum()), int((y == k).sum())] for k in [0, 1]}
skew = X.skew().sort_values(ascending=False)
R["skew_top"] = {k: round(float(v), 2) for k, v in skew.head(5).items()}

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
R["split"] = {"train": int(len(Xtr)), "test": int(len(Xte)), "train_pos": int(ytr.sum()), "test_pos": int(yte.sum())}

cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "auc": "roc_auc"}

def cv_eval(model, Xd, yd, cv=cv5):
    res = cross_validate(model, Xd, yd, cv=cv, scoring=SCORING, n_jobs=-1)
    return {k.replace("test_", ""): [round(float(np.mean(v)), 4), round(float(np.std(v)), 4)]
            for k, v in res.items() if k.startswith("test_")}

# ---------- 标准化必要性 ----------
def svm_pipe(c=1.0, g="scale"):
    return Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="rbf", C=c, gamma=g, probability=True, random_state=42))])

R["scale_demo"] = {
    "原始量纲": cv_eval(SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42), Xtr, ytr),
    "Z-score标准化": cv_eval(svm_pipe(), Xtr, ytr),
    "Min-Max归一化": cv_eval(Pipeline([("sc", MinMaxScaler()), ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42))]), Xtr, ytr),
    "Robust缩放": cv_eval(Pipeline([("sc", RobustScaler()), ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42))]), Xtr, ytr),
}

# ---------- PCA ----------
pca_raw = PCA().fit(Xtr.values)
R["pca_raw_n95"] = int(np.argmax(np.cumsum(pca_raw.explained_variance_ratio_) >= 0.95) + 1)
R["pca_raw_var1"] = round(float(pca_raw.explained_variance_ratio_[0]), 4)
sc_all = StandardScaler().fit(Xtr)
pca_std = PCA().fit(sc_all.transform(Xtr))
cum = np.cumsum(pca_std.explained_variance_ratio_)
R["pca_n90"] = int(np.argmax(cum >= 0.90) + 1)
R["pca_n95"] = int(np.argmax(cum >= 0.95) + 1)
R["pca_n99"] = int(np.argmax(cum >= 0.99) + 1)
R["pca_var_top"] = [round(float(v), 4) for v in pca_std.explained_variance_ratio_[:5]]
R["pca_cum"] = [round(float(v), 4) for v in cum]     # 全 30 维

# ---------- 特征选择对比（统一以 SVM 为分类器） ----------
imp_rf = pd.Series(RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(Xtr, ytr).feature_importances_, index=FEATS).sort_values(ascending=False)
fscore, _ = f_classif(Xtr, ytr)
mi = mutual_info_classif(Xtr, ytr, random_state=42)
R["importance_top10"] = {k: round(float(v), 4) for k, v in imp_rf.head(10).items()}
R["fscore_top10"] = {c: round(float(s), 1) for c, s in pd.Series(fscore, index=FEATS).sort_values(ascending=False).head(10).items()}

def svm_clf():
    return SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42)

schemes = {
    "全部特征": None,
    "过滤法-F检验(k=10)": "f",
    "过滤法-互信息(k=10)": "mi",
    "包装法-RFE(k=10)": "rfe",
    "嵌入法-RF重要性(k=10)": "rf",
    "PCA(95%方差)": "pca",
}
fs_res, fs_names = {}, {}
for name, kind in schemes.items():
    if kind is None:
        pipe = Pipeline([("sc", StandardScaler()), ("clf", svm_clf())]); nf, names = 30, FEATS
    elif kind == "f":
        pipe = Pipeline([("sc", StandardScaler()), ("sel", SelectKBest(f_classif, k=10)), ("clf", svm_clf())]); nf = 10
        names = list(pd.Series(fscore, index=FEATS).sort_values(ascending=False).head(10).index)
    elif kind == "mi":
        pipe = Pipeline([("sc", StandardScaler()), ("sel", SelectKBest(lambda A, b: mutual_info_classif(A, b, random_state=42), k=10)), ("clf", svm_clf())]); nf = 10
        names = list(pd.Series(mi, index=FEATS).sort_values(ascending=False).head(10).index)
    elif kind == "rfe":
        pipe = Pipeline([("sc", StandardScaler()), ("sel", RFE(LogisticRegression(max_iter=3000), n_features_to_select=10, step=1)), ("clf", svm_clf())]); nf = 10
        pipe.fit(Xtr, ytr); names = list(np.array(FEATS)[pipe.named_steps["sel"].support_])
    elif kind == "rf":
        names = list(imp_rf.head(10).index); idx = [FEATS.index(c) for c in names]
        sub = Pipeline([("sc", StandardScaler()), ("clf", svm_clf())])
        r = cv_eval(sub, Xtr.iloc[:, idx], ytr)
        sub.fit(Xtr.iloc[:, idx], ytr)
        p = sub.predict(Xte.iloc[:, idx]); pb = sub.predict_proba(Xte.iloc[:, idx])[:, 1]
        fs_res[name] = {"n_features": 10, "cv": r, "test_acc": round(float(accuracy_score(yte, p)), 4),
                        "test_f1": round(float(f1_score(yte, p)), 4), "test_auc": round(float(roc_auc_score(yte, pb)), 4),
                        "features": names}
        fs_names[name] = names
        continue
    else:
        pipe = Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=R["pca_n95"], random_state=42)), ("clf", svm_clf())])
        nf, names = R["pca_n95"], ["PC1…PC%d" % R["pca_n95"]]
    r = cv_eval(pipe, Xtr, ytr)
    pipe.fit(Xtr, ytr)
    p = pipe.predict(Xte); pb = pipe.predict_proba(Xte)[:, 1]
    fs_res[name] = {"n_features": nf, "cv": r, "test_acc": round(float(accuracy_score(yte, p)), 4),
                    "test_f1": round(float(f1_score(yte, p)), 4), "test_auc": round(float(roc_auc_score(yte, pb)), 4),
                    "features": names}
    fs_names[name] = names
R["feature_selection"] = fs_res

# ---------- 主模型调参 ----------
param_grid = {"clf__C": [0.1, 1, 10, 100, 1000],
              "clf__gamma": ["scale", 0.001, 0.005, 0.01, 0.05, 0.1]}
pipe_main = Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="rbf", probability=True, random_state=42))])
t0 = time.time()
gs = GridSearchCV(pipe_main, param_grid, scoring="f1", cv=cv5, n_jobs=-1, refit=True)
gs.fit(Xtr, ytr)
R["grid_time"] = round(time.time() - t0, 1)
R["grid_n"] = int(len(gs.cv_results_["params"]))
R["best_params"] = {"C": gs.best_params_["clf__C"],
                    "gamma": gs.best_params_["clf__gamma"] if isinstance(gs.best_params_["clf__gamma"], str) else round(float(gs.best_params_["clf__gamma"]), 5)}
R["best_cv_f1"] = round(float(gs.best_score_), 4)
R["best_cv_acc"] = round(float(gs.cv_results_["mean_test_score"][gs.best_index_]), 4)
order = np.argsort(-gs.cv_results_["mean_test_score"])[:8]
R["grid_top"] = [{"C": gs.cv_results_["params"][i]["clf__C"],
                  "gamma": gs.cv_results_["params"][i]["clf__gamma"],
                  "mean_f1": round(float(gs.cv_results_["mean_test_score"][i]), 4),
                  "std": round(float(gs.cv_results_["std_test_score"][i]), 4)} for i in order]

best = gs.best_estimator_
C_best = gs.best_params_["clf__C"]; g_best = gs.best_params_["clf__gamma"]
if g_best == "scale":
    g_num = 1.0 / (Xtr.shape[1] * Xtr.values.var())
else:
    g_num = float(g_best)
R["gamma_numeric"] = round(float(g_num), 6)

# 10 折交叉验证
R["cv10"] = cv_eval(best, X, y, cv=cv10)
R["cv10_oof"] = None
oof = cross_val_predict(best, X, y, cv=cv10, n_jobs=-1)
R["cv10_oof"] = {"acc": round(float(accuracy_score(y, oof)), 4), "f1": round(float(f1_score(y, oof)), 4)}

pred = best.predict(Xte); prob = best.predict_proba(Xte)[:, 1]
cm = confusion_matrix(yte, pred)
R["test"] = {"acc": round(float(accuracy_score(yte, pred)), 4),
             "precision": round(float(precision_score(yte, pred)), 4),
             "recall": round(float(recall_score(yte, pred)), 4),
             "f1": round(float(f1_score(yte, pred)), 4),
             "auc": round(float(roc_auc_score(yte, prob)), 4),
             "ap": round(float(average_precision_score(yte, prob)), 4),
             "cm": cm.tolist(),
             "train_acc": round(float(best.score(Xtr, ytr)), 4),
             "errors": int((pred != yte).sum()),
             "support_vectors": int(best.named_steps["clf"].n_support_.sum()),
             "sv_ratio": round(float(best.named_steps["clf"].n_support_.sum() / len(ytr)), 4)}
R["cm_detail"] = {"恶性正确(TN)": int(cm[0, 0]), "恶性误判为良性(FP)": int(cm[0, 1]),
                  "良性误判为恶性(FN)": int(cm[1, 0]), "良性正确(TP)": int(cm[1, 1])}
R["specificity"] = round(float(cm[0, 0] / (cm[0, 0] + cm[0, 1])), 4)

# ---------- 对照模型 ----------
models = {
    "逻辑回归": Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=5000, random_state=42))]),
    "决策树(CART)": DecisionTreeClassifier(random_state=42),
    "K近邻(k=5)": Pipeline([("sc", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))]),
    "随机森林": RandomForestClassifier(n_estimators=100, max_features="log2", random_state=42, n_jobs=-1),
    "主模型·RBF-SVM": best,
}
R["baseline"] = {}
for name, m in models.items():
    r = cv_eval(m, Xtr, ytr)
    m.fit(Xtr, ytr)
    p = m.predict(Xte); pb = m.predict_proba(Xte)[:, 1]
    R["baseline"][name] = {"cv": r, "test_acc": round(float(accuracy_score(yte, p)), 4),
                           "test_f1": round(float(f1_score(yte, p)), 4),
                           "test_auc": round(float(roc_auc_score(yte, pb)), 4),
                           "train_acc": round(float(m.score(Xtr, ytr)), 4),
                           "errors": int((p != yte).sum())}

# 线性核对照
lin = Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="linear", C=1.0, probability=True, random_state=42))])
R["linear_svm"] = {"cv": cv_eval(lin, Xtr, ytr)}
lin.fit(Xtr, ytr)
R["linear_svm"]["test_acc"] = round(float(lin.score(Xte, yte)), 4)

# 显著性检验（主模型 vs 对照）
def mcnemar(a, b, yt):
    e1 = a != yt.values if hasattr(yt, "values") else a != yt
    e2 = b != yt.values if hasattr(yt, "values") else b != yt
    b01 = int(np.sum(e1 & ~e2)); b10 = int(np.sum(~e1 & e2))
    p = stats.binomtest(min(b01, b10), b01 + b10, 0.5).pvalue if b01 + b10 > 0 else 1.0
    return {"a_only_wrong": b01, "b_only_wrong": b10, "p": round(float(p), 3)}
R["mcnemar"] = {}
for name, m in models.items():
    if name.startswith("主模型"):
        continue
    R["mcnemar"][name] = mcnemar(pred, m.predict(Xte), yte)

def cv52(ma, mb, reps=5):
    Xa, ya = X.values, y.values; diffs = []
    from sklearn.base import clone
    for r in range(reps):
        skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=500 + r)
        for tr, te in skf.split(Xa, ya):
            accs = []
            for m in (ma, mb):
                mm = clone(m).fit(Xa[tr], ya[tr]); accs.append(accuracy_score(ya[te], mm.predict(Xa[te])))
            diffs.append(accs[0] - accs[1])
    d = np.array(diffs); t, p = stats.ttest_1samp(d, 0.0)
    return {"mean_diff": round(float(d.mean()), 4), "t": round(float(t), 3), "p": round(float(p), 4)}
R["cv52"] = {name: cv52(best, m) for name, m in models.items() if not name.startswith("主模型")}

# ---------- 学习曲线 ----------
sizes, tr_sc, va_sc = learning_curve(best, Xtr, ytr, cv=cv5, scoring="accuracy",
                                     train_sizes=np.linspace(0.15, 1.0, 8), n_jobs=-1, random_state=42)
R["learning_curve"] = {"sizes": [int(s) for s in sizes], "train": [round(float(np.mean(v)), 4) for v in tr_sc],
                       "valid": [round(float(np.mean(v)), 4) for v in va_sc],
                       "train_std": [round(float(np.std(v)), 4) for v in tr_sc],
                       "valid_std": [round(float(np.std(v)), 4) for v in va_sc]}

# ---------- 验证曲线：C 与 gamma ----------
Cs = [0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000]
gams = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
tr_C, va_C = validation_curve(Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="rbf", gamma=g_num, random_state=42))]),
                              Xtr, ytr, param_name="clf__C", param_range=Cs, cv=cv5, scoring="accuracy", n_jobs=-1)
tr_g, va_g = validation_curve(Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="rbf", C=C_best, random_state=42))]),
                              Xtr, ytr, param_name="clf__gamma", param_range=gams, cv=cv5, scoring="accuracy", n_jobs=-1)
R["vcurve_C"] = {"x": Cs, "train": [round(float(np.mean(v)), 4) for v in tr_C], "valid": [round(float(np.mean(v)), 4) for v in va_C]}
R["vcurve_g"] = {"x": gams, "train": [round(float(np.mean(v)), 4) for v in tr_g], "valid": [round(float(np.mean(v)), 4) for v in va_g]}

# ---------- 自编 SVM（对偶坐标下降） ----------
def rbf_kernel(A, B, gamma):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(d, 0))

class MySVM:
    """自编 RBF-SVM：最小化 0.5*a'Qa - 1'a, 0<=a<=C，采用对偶坐标下降求解"""
    def __init__(self, C=1.0, gamma=0.05, tol=1e-3, max_iter=300, seed=0):
        self.C, self.gamma, self.tol, self.max_iter, self.seed = C, gamma, tol, max_iter, seed

    def fit(self, Xd, yd):
        Xd = np.asarray(Xd, float)
        yv = np.where(np.asarray(yd) == 1, 1.0, -1.0)
        m = len(yv); self.X_, self.y_ = Xd, yv
        K = rbf_kernel(Xd, Xd, self.gamma); diag = np.diag(K).copy()
        a = np.zeros(m); f = np.zeros(m)
        rng = np.random.RandomState(self.seed)
        it, pg_max = 0, np.inf
        while it < self.max_iter:
            it += 1; pg_max = 0.0
            for i in rng.permutation(m):
                G = yv[i] * f[i] - 1.0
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
                    f += (a[i] - a_old) * yv[i] * K[:, i]
            if pg_max <= self.tol:
                break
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

Xs_tr = sc_all.transform(Xtr); Xs_te = sc_all.transform(Xte)
t0 = time.time()
my = MySVM(C=C_best, gamma=g_num).fit(Xs_tr, ytr.values)
my_time = time.time() - t0
my_pred = my.predict(Xs_te)
R["mysvm"] = {"C": C_best, "gamma": round(g_num, 6),
              "train_acc": round(float(accuracy_score(ytr, my.predict(Xs_tr))), 4),
              "test_acc": round(float(accuracy_score(yte, my_pred)), 4),
              "test_f1": round(float(f1_score(yte, my_pred)), 4),
              "test_recall": round(float(recall_score(yte, my_pred)), 4),
              "test_specificity": round(float(((my_pred == 0) & (yte.values == 0)).sum() / (yte.values == 0).sum()), 4),
              "n_support": int(len(my.support_)), "iters": int(my.iters_),
              "fit_seconds": round(my_time, 3),
              "agree_with_sklearn": round(float((my_pred == pred).mean()), 4)}
sk_time = end = None
t0 = time.time(); SVC(kernel="rbf", C=C_best, gamma=g_best).fit(sc_all.transform(Xtr), ytr); sk_time = time.time() - t0
R["sk_time"] = round(sk_time, 3)

# ---------- 图1 ----------
fig, ax = plt.subplots(figsize=(5.0, 3.1))
bars = ax.bar(["恶性（0）", "良性（1）"], [vc[0], vc[1]], color=["#8C8C8C", "#4C72B0"], width=0.45)
for b, v in zip(bars, [vc[0], vc[1]]):
    ax.text(b.get_x() + b.get_width() / 2, v + 8, f"{v}（{v/len(y)*100:.1f}%）", ha="center", fontsize=9.5)
ax.set_ylabel("样 本 数"); ax.set_ylim(0, 430); ax.set_title("")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig1_label.png"), bbox_inches="tight"); plt.close()

# ---------- 图3 PCA ----------
fig, ax = plt.subplots(figsize=(5.4, 3.3))
ax.plot(range(1, 31), cum, marker="o", ms=3, color="#4C72B0", label="累计解释方差")
ax.axhline(0.95, ls="--", lw=1, color="#C44E52")
ax.axvline(R["pca_n95"], ls=":", lw=1, color="#C44E52")
ax.annotate(f"{R['pca_n95']} 个主成分达 95%", xy=(R["pca_n95"], 0.95), xytext=(R["pca_n95"] + 2, 0.78),
            fontsize=8.5, arrowprops=dict(arrowstyle="->", lw=0.8))
ax.set_xlabel("主成分个数"); ax.set_ylabel("累 计 解 释 方 差 比 例"); ax.set_ylim(0.42, 1.02)
ax.set_title("")
ax.legend(frameon=False, fontsize=8.5); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig3_pca.png"), bbox_inches="tight"); plt.close()

# ---------- 图5 特征选择对比 ----------
names = list(fs_res.keys())
accs = [fs_res[n]["cv"]["accuracy"][0] for n in names]
aucs = [fs_res[n]["cv"]["auc"][0] for n in names]
fig, ax = plt.subplots(figsize=(7.4, 3.5))
xpos = np.arange(len(names)); w = 0.36
b1 = ax.bar(xpos - w / 2, accs, w, label="5折CV准确率", color="#4C72B0")
b2 = ax.bar(xpos + w / 2, aucs, w, label="5折CV AUC", color="#DD8452")
for bs in (b1, b2):
    for b in bs:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.0015, f"{b.get_height():.3f}", ha="center", fontsize=6.4)
ax.set_xticks(xpos); ax.set_xticklabels([f"{n}\n({fs_res[n]['n_features']}维)" for n in names], fontsize=7)
ax.set_ylim(0.90, 1.02); ax.set_ylabel("得 分")
ax.set_title("")
ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.30))
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig5_fs.png"), bbox_inches="tight"); plt.close()

# ---------- 图6 学习曲线 ----------
lc = R["learning_curve"]
fig, ax = plt.subplots(figsize=(5.6, 3.6))
ax.plot(lc["sizes"], lc["train"], "o-", color="#C44E52", ms=3.5, label="训练集得分")
ax.plot(lc["sizes"], lc["valid"], "s-", color="#4C72B0", ms=3.5, label="5折交叉验证得分")
ax.fill_between(lc["sizes"], np.array(lc["train"]) - np.array(lc["train_std"]), np.array(lc["train"]) + np.array(lc["train_std"]), color="#C44E52", alpha=0.12)
ax.fill_between(lc["sizes"], np.array(lc["valid"]) - np.array(lc["valid_std"]), np.array(lc["valid"]) + np.array(lc["valid_std"]), color="#4C72B0", alpha=0.12)
ax.set_xlabel("训练样本数"); ax.set_ylabel("准 确 率"); ax.set_title("")
ax.legend(frameon=False, fontsize=8.5, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig6_learning.png"), bbox_inches="tight"); plt.close()

# ---------- 图7 混淆矩阵 ----------
fig, ax = plt.subplots(figsize=(4.6, 3.6))
fig.subplots_adjust(left=0.24, right=0.97, top=0.97, bottom=0.20)
ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(["恶性", "良性"]); ax.set_yticklabels(["恶性", "良性"])
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=13,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xlabel("预测类别"); ax.set_ylabel("真 实 类 别"); ax.set_title("")
plt.savefig(os.path.join(FIG, "fig7_cm.png"), bbox_inches="tight", pad_inches=0.18); plt.close()

# ---------- 图8 ROC ----------
fig, ax = plt.subplots(figsize=(4.7, 4.1))
fpr, tpr, _ = roc_curve(yte, prob)
ax.plot(fpr, tpr, color="#C44E52", lw=2.2, label=f"RBF-SVM（主模型, AUC={R['test']['auc']:.3f}）")
for nm, key, col in [("逻辑回归", "逻辑回归", "#4C72B0"), ("随机森林", "随机森林", "#55A868"), ("决策树", "决策树(CART)", "#8172B2")]:
    pb = models[key].predict_proba(Xte)[:, 1]
    f2, t2, _ = roc_curve(yte, pb)
    ax.plot(f2, t2, lw=1, ls="--", color=col, label=f"{nm} (AUC={roc_auc_score(yte, pb):.3f})")
ax.plot([0, 1], [0, 1], ls=":", color="gray", lw=0.9)
ax.set_xlabel("假正率 FPR"); ax.set_ylabel("真 正 率 TPR"); ax.set_title("")
ax.legend(frameon=False, fontsize=7.4, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig8_roc.png"), bbox_inches="tight"); plt.close()

# ---------- 图9 验证曲线（双面板） ----------
vc, vg = R["vcurve_C"], R["vcurve_g"]
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
axes[0].semilogx(vc["x"], vc["train"], "o-", color="#C44E52", ms=3, label="训练集")
axes[0].semilogx(vc["x"], vc["valid"], "s-", color="#4C72B0", ms=3, label="交叉验证")
axes[0].set_xlabel("惩罚系数 C（对数刻度）"); axes[0].set_ylabel("准 确 率"); axes[0].set_title("(a) C 的影响", fontsize=9.5)
axes[0].legend(frameon=False, fontsize=8)
axes[1].semilogx(vg["x"], vg["train"], "o-", color="#C44E52", ms=3, label="训练集")
axes[1].semilogx(vg["x"], vg["valid"], "s-", color="#4C72B0", ms=3, label="交叉验证")
axes[1].set_xlabel("核宽度参数 gamma（对数刻度）"); axes[1].set_title("(b) gamma 的影响", fontsize=9.5)
axes[1].legend(frameon=False, fontsize=8)
for a in axes:
    a.spines[["top", "right"]].set_visible(False); a.set_ylim(0.5, 1.02)
fig.suptitle("")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig9_vcurve.png"), bbox_inches="tight"); plt.close()

R["corr_pairs_gt09"] = int((X.corr().abs().values[np.triu_indices(30, 1)] > 0.9).sum())
R["corr_max"] = round(float(X.corr().abs().values[np.triu_indices(30, 1)].max()), 4)

with open(os.path.join(BASE, "results2.json"), "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=2)

print(json.dumps({k: R[k] for k in ["n_samples", "n_features", "label_counts", "missing_total", "dup_rows",
                                    "outlier_total", "outlier_max", "rows_with_outlier", "outlier_by_class",
                                    "split", "pca_raw_n95", "pca_n95", "pca_n99", "best_params", "gamma_numeric",
                                    "best_cv_f1", "grid_n", "grid_time", "test", "cm_detail", "cv10", "cv10_oof",
                                    "mysvm", "sk_time", "mcnemar", "cv52", "corr_max", "corr_pairs_gt09",
                                    "specificity"]}, ensure_ascii=False, indent=2))
print("figs:", sorted(os.listdir(FIG)))
