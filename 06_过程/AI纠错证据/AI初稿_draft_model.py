"""
上市公司财务风险预测：逻辑回归 + 随机森林
标签 risk_label = 下一年度是否被风险警示(ST)

用法:  python draft_model.py [数据目录]
数据目录默认是本脚本旁边的 data/，里面放 financial_panel.csv 和 company_info.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "data"
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)


def title(s):
    print("\n" + "=" * 70 + "\n" + s + "\n" + "=" * 70)


# ---------------------------------------------------------------- 1. 读数据
panel = pd.read_csv(DATA_DIR / "financial_panel.csv", encoding="utf-8-sig")
info = pd.read_csv(DATA_DIR / "company_info.csv", encoding="utf-8-sig")
df = panel.merge(info, on="company_id", how="left", validate="m:1")
df = df.sort_values(["company_id", "year"]).reset_index(drop=True)

title("1. 数据概况")
print(f"财务面板 {panel.shape}, 公司信息 {info.shape}, 合并后 {df.shape}")
print(f"公司数 {df.company_id.nunique()}, 年份 {sorted(int(v) for v in df.year.unique())}")
print("各年份 risk_label 分布:")
print(df.groupby("year")["risk_label"].agg(样本数="count", 风险数="sum", 风险占比="mean").round(3))
print(f"整体风险占比 {df.risk_label.mean():.3f}")

# ---------------------------------------------------------------- 2. 缺失值
title("2. 缺失值处理")
miss = df.isna().sum()
print("原始缺失计数:\n" + miss[miss > 0].to_string())

# (a) 总资产 = 总负债 + 所有者权益。先核对恒等式在非缺失行上成立，再用它补缺失
ok = df.total_assets.notna()
gap = ((df.total_assets - df.total_liabilities - df.equity).abs() / df.total_assets)[ok].max()
print(f"会计恒等式核对: 非缺失行 |资产-负债-权益|/资产 最大 {gap:.2e}")
df["total_assets"] = df["total_assets"].fillna(df["total_liabilities"] + df["equity"])

# (b) 上年营收 = 同公司上一年的营收。先核对，再补 2024/2025 行里缺失的
lag_rev = df.groupby("company_id")["revenue"].shift(1)
chk = df.revenue_prev.notna() & lag_rev.notna()
print(f"revenue_prev 与上一年 revenue 核对: {np.isclose(df.revenue_prev[chk], lag_rev[chk]).mean():.3f} 一致 (n={chk.sum()})")
n_fill = (df.revenue_prev.isna() & lag_rev.notna()).sum()
df["revenue_prev"] = df["revenue_prev"].fillna(lag_rev)
print(f"用恒等式/上一年数据补上: total_assets 1 个, revenue_prev {n_fill} 个")

# (c) 其余缺失(current_assets/current_liabilities/interest_expense/2023 年 revenue_prev)
#     无法由其他列推出：先保留为 NaN，算完比率后在 Pipeline 里用训练集中位数填补
miss = df[["total_assets", "current_assets", "current_liabilities", "interest_expense", "revenue_prev"]].isna().sum()
print("补完后仍缺失(留给 Pipeline 中位数填补):\n" + miss[miss > 0].to_string())

# ---------------------------------------------------------------- 3. 特征
# 金额是绝对数，随公司规模变化，所以全部转成比率；极端值按固定范围截断(不看标签)
ta = df.total_assets
X = pd.DataFrame(index=df.index)
X["debt_ratio"] = df.total_liabilities / ta
X["current_ratio"] = (df.current_assets / df.current_liabilities).clip(0, 6)
X["cash_to_assets"] = df.cash / ta
X["roa"] = df.net_profit / ta
X["roe"] = df.net_profit / df.equity
X["net_margin"] = df.net_profit / df.revenue
X["gross_margin"] = df.gross_profit / df.revenue
X["ocf_to_assets"] = df.operating_cash_flow / ta
X["interest_cover"] = (df.ebit / df.interest_expense).clip(-5, 15)
X["receivable_to_rev"] = df.receivables / df.revenue
X["inventory_to_rev"] = df.inventory / df.revenue
X["rev_growth"] = (df.revenue / df.revenue_prev - 1).clip(-1, 3)
X["profit_change"] = (df.net_profit - df.net_profit_prev) / ta
X["loss"] = (df.net_profit < 0).astype(int)
X["loss_2yr"] = ((df.net_profit < 0) & (df.net_profit_prev < 0)).astype(int)
X["audit_opinion"] = df.audit_opinion
X["pledge_ratio"] = df.pledge_ratio
X["log_assets"] = np.log(ta)
X["listing_age"] = df.year - df.listing_year
X["log_employees"] = np.log(df.employees)
X = pd.concat([X, pd.get_dummies(df.industry, prefix="ind", dtype=int)], axis=1)  # 行业 one-hot；region 不用
assert not np.isinf(X.to_numpy(dtype=float)).any()
y = df["risk_label"]
groups = df["company_id"]

title("3. 特征")
print(f"共 {X.shape[1]} 个特征: {list(X.columns)}")
print(f"特征中仍有缺失的列(Pipeline 内中位数填补): {X.columns[X.isna().any()].tolist()}")

# ---------------------------------------------------------------- 4. 模型与切分
# 超参数事先定好，没有调参
models = {
    "LogisticRegression": make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)),
    "RandomForest": make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=5, max_features="sqrt",
                               class_weight="balanced_subsample", random_state=SEED, n_jobs=1)),
}

# 时间切分: 2023、2024 年的行训练，2025 年的行测试(同一家公司的行不会同时出现在两边的同一年，
# 但公司会跨训练/测试出现，这和"拿历史数据预测下一期"的实际用法一致)
tr = (df.year <= 2024).to_numpy()
te = (df.year == 2025).to_numpy()
Xtr, ytr, gtr = X[tr], y[tr], groups[tr]
Xte, yte = X[te], y[te]

title("4. 切分方式")
print(f"训练集: 2023-2024 年, {tr.sum()} 行, 风险 {ytr.sum()} ({ytr.mean():.3f})")
print(f"测试集: 2025 年, {te.sum()} 行, 风险 {yte.sum()} ({yte.mean():.3f})")
print("类别不平衡处理: class_weight='balanced'(LR) / 'balanced_subsample'(RF); 不做过采样")
print("阈值: 在训练集内按公司分组 5 折得到样本外概率, 取 Youden J(TPR-FPR 最大)处的阈值; 同时也报告 0.5")


def metrics_at(y_true, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn)
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    return dict(thr=thr, acc=(tp + tn) / len(y_true), bal_acc=balanced_accuracy_score(y_true, pred),
                precision=prec, recall=rec, f1=f1, TN=tn, FP=fp, FN=fn, TP=tp)


def boot_auc_ci(y_true, p, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        if y_true[i].min() != y_true[i].max():
            out.append(roc_auc_score(y_true[i], p[i]))
    return np.percentile(out, [2.5, 97.5])


# ---------------------------------------------------------------- 5. 时间切分评估
title("5. 测试集(2025 年)评估")
base_rate = yte.mean()
rows = []
fitted = {}
for name, model in models.items():
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(model, Xtr, ytr, groups=gtr, cv=cv, method="predict_proba")[:, 1]
    fpr, tpr, thr = roc_curve(ytr, oof)
    thr_opt = float(thr[np.argmax(tpr - fpr)])
    print(f"\n[{name}] 训练集分组 CV 样本外 AUC = {roc_auc_score(ytr, oof):.3f}, Youden 阈值 = {thr_opt:.3f}")

    m = clone(model).fit(Xtr, ytr)
    fitted[name] = m
    p = m.predict_proba(Xte)[:, 1]
    lo, hi = boot_auc_ci(yte, p)
    print(f"[{name}] 测试集 AUC = {roc_auc_score(yte, p):.3f} (bootstrap 95% 区间 {lo:.3f}-{hi:.3f}), "
          f"PR-AUC = {average_precision_score(yte, p):.3f} (随机水平 = {base_rate:.3f})")
    for label, t in [("阈值0.5", 0.5), ("阈值Youden", thr_opt)]:
        rows.append({"model": name, "rule": label, **metrics_at(yte, p, t)})

# 朴素基线
rows.append({"model": "基线:全判无风险", "rule": "-", "thr": np.nan, "acc": 1 - base_rate, "bal_acc": 0.5,
             "precision": float("nan"), "recall": 0.0, "f1": 0.0,
             "TN": int((yte == 0).sum()), "FP": 0, "FN": int(yte.sum()), "TP": 0})
rows.append({"model": "基线:全判有风险", "rule": "-", "thr": np.nan, "acc": base_rate, "bal_acc": 0.5,
             "precision": base_rate, "recall": 1.0, "f1": 2 * base_rate / (1 + base_rate),
             "TN": 0, "FP": int((yte == 0).sum()), "FN": 0, "TP": int(yte.sum())})
res = pd.DataFrame(rows)
print("\n测试集分类指标(含朴素基线):")
print(res.round(3).to_string(index=False))

# 单特征参照: 不训练，直接拿 debt_ratio(越高越危险)当风险分数。这个特征是看完重要性后挑的参照物，
# 用来回答"复杂模型比一条简单规则好多少"，所以训练集和测试集都报告
print(f"\n参照: 只用 debt_ratio 当分数(不建模) AUC: 训练集 {roc_auc_score(ytr, Xtr['debt_ratio']):.3f}, "
      f"测试集 {roc_auc_score(yte, Xte['debt_ratio']):.3f}")

# ---------------------------------------------------------------- 6. 按公司分组的重复交叉验证
title("6. 全部 240 行: 按公司分组的 5 折 x 5 次重复交叉验证 (同一公司不会同时在训练和验证里)")
cv_imp = {}
for name, model in models.items():
    aucs, aps, imps = [], [], []
    for r in range(5):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=r)
        for a, b in cv.split(X, y, groups):
            m = clone(model).fit(X.iloc[a], y.iloc[a])
            p = m.predict_proba(X.iloc[b])[:, 1]
            aucs.append(roc_auc_score(y.iloc[b], p))
            aps.append(average_precision_score(y.iloc[b], p))
            est = m[-1]
            imps.append(est.feature_importances_ if name == "RandomForest" else est.coef_[0])
    cv_imp[name] = np.array(imps)
    print(f"[{name}] AUC = {np.mean(aucs):.3f} ± {np.std(aucs):.3f} (25 个验证折, 最小 {np.min(aucs):.3f}, 最大 {np.max(aucs):.3f}); "
          f"PR-AUC = {np.mean(aps):.3f} ± {np.std(aps):.3f} (随机水平 {y.mean():.3f})")

# ---------------------------------------------------------------- 7. 特征重要性
title("7. 最重要的特征")
cols = X.columns

rf_fit = fitted["RandomForest"]
imp_tree = pd.Series(rf_fit[-1].feature_importances_, index=cols).sort_values(ascending=False)
print("\n(a) 随机森林 impurity 重要性, 训练集拟合, Top 10:")
print(imp_tree.head(10).round(4).to_string())

pi = permutation_importance(rf_fit, Xte, yte, scoring="roc_auc", n_repeats=20, random_state=SEED, n_jobs=1)
imp_perm = pd.DataFrame({"AUC下降均值": pi.importances_mean, "标准差": pi.importances_std}, index=cols)
print("\n(b) 随机森林 permutation 重要性(测试集, 打乱该特征后 AUC 下降多少), Top 10:")
print(imp_perm.sort_values("AUC下降均值", ascending=False).head(10).round(4).to_string())

m_rf = cv_imp["RandomForest"]
imp_cv = pd.DataFrame({"重要性均值": m_rf.mean(0), "标准差": m_rf.std(0)}, index=cols)
print("\n(c) 随机森林 impurity 重要性, 25 次分组 CV 拟合的平均, Top 10:")
print(imp_cv.sort_values("重要性均值", ascending=False).head(10).round(4).to_string())

coef_tr = pd.Series(fitted["LogisticRegression"][-1].coef_[0], index=cols)
print("\n(d) 逻辑回归标准化系数(训练集拟合; 正=风险更高), 按绝对值 Top 10:")
print(coef_tr.reindex(coef_tr.abs().sort_values(ascending=False).index).head(10).round(3).to_string())

m_lr = cv_imp["LogisticRegression"]
coef_cv = pd.DataFrame({"系数均值": m_lr.mean(0), "标准差": m_lr.std(0),
                        "符号一致比例": np.maximum((m_lr > 0).mean(0), (m_lr < 0).mean(0))}, index=cols)
print("\n(e) 逻辑回归标准化系数, 25 次分组 CV 拟合的平均, 按|均值| Top 10:")
print(coef_cv.reindex(coef_cv["系数均值"].abs().sort_values(ascending=False).index).head(10).round(3).to_string())
