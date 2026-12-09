# -*- coding: utf-8 -*-
# 《人工智能工具应用实践》期末大作业 · 题目E
# 作者：作者信息见提交材料
# 公共部分：路径、随机种子、特征口径、只用训练期统计量的预处理、评估指标、记分卡分数换算。
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "01_数据" / "清洗后数据"
OUT = ROOT / "02_分析" / "中间结果"
FIG = ROOT / "02_分析" / "图表"
SEED = 20261015                       # 教师发放的随机种子
COST_FN, COST_FP = 5, 1               # 题设代价：漏判:误判 = 5:1
THEORY_THR = COST_FP / (COST_FP + COST_FN)   # 概率校准时的理论最优阈值 = 1/6
PDO = 10                              # 记分卡：每 +10 分 = 风险几率翻倍
BASE_SCORE = 50                       # 50 分 = 代价最优阈值所在位置

# 特征口径：键, 中文名, 类别, 公式, 预期方向(+ 越大风险越高 / - 越大风险越低)
FEATURES = [
    ("lev",      "资产负债率",       "偿债能力", "总负债/总资产",                     "+"),
    ("cur",      "流动比率",         "偿债能力", "流动资产/流动负债",                 "-"),
    ("quick",    "速动比率",         "偿债能力", "(流动资产-存货)/流动负债",          "-"),
    ("cash_cl",  "现金比率",         "偿债能力", "货币资金/流动负债",                 "-"),
    ("icr",      "利息保障倍数",     "偿债能力", "息税前利润/利息费用",               "-"),
    ("roa",      "总资产净利率",     "盈利能力", "净利润/总资产",                     "-"),
    ("roe",      "净资产收益率",     "盈利能力", "净利润/所有者权益",                 "-"),
    ("npm",      "营业净利率",       "盈利能力", "净利润/营业收入",                   "-"),
    ("gpm",      "毛利率",           "盈利能力", "毛利/营业收入",                     "-"),
    ("loss",     "亏损标记",         "盈利能力", "净利润<0 记 1",                     "+"),
    ("ato",      "总资产周转率",     "营运能力", "营业收入/总资产",                   "-"),
    ("rec_turn", "应收账款周转率",   "营运能力", "营业收入/应收账款",                 "-"),
    ("inv_turn", "存货周转率",       "营运能力", "(营业收入-毛利)/存货",              "-"),
    ("ocf_ta",   "经营现金流/总资产", "现金流",  "经营活动现金流量净额/总资产",       "-"),
    ("ocf_cl",   "经营现金流/流动负债", "现金流", "经营活动现金流量净额/流动负债",    "-"),
    ("accrual",  "应计比率",         "现金流",   "(净利润-经营现金流)/总资产",        "+"),
    ("rev_g",    "营业收入增长率",   "成长能力", "营业收入/上年营业收入-1",           "-"),
    ("np_chg",   "净利润变动/总资产", "成长能力", "(净利润-上年净利润)/总资产",       "-"),
    ("ln_ta",    "资产规模",         "规模与上市年限", "ln(总资产)",                  "-"),
    ("age",      "上市年限",         "规模与上市年限", "年度-上市年份",               "-"),
]
FEAT_KEYS = [f[0] for f in FEATURES]
FEAT_NAME = {f[0]: f[1] for f in FEATURES}
BINARY = {"loss"}
# 泄漏排查后不进入主模型、只做敏感性分析的字段（理由见 06_过程/泄漏排查表）
AUX_FIELDS = ["audit_opinion", "pledge_ratio"]


def load(version="v1"):
    return pd.read_csv(CLEAN / f"panel_{version}.csv", encoding="utf-8-sig")


def make_features(df):
    """由报表原始项目计算比率特征。只用第 t 年年报（含其中的上年比较数）及公司静态属性。"""
    f = df
    x = pd.DataFrame(index=df.index)
    x["lev"] = f.total_liabilities / f.total_assets
    x["cur"] = f.current_assets / f.current_liabilities
    x["quick"] = (f.current_assets - f.inventory) / f.current_liabilities
    x["cash_cl"] = f.cash / f.current_liabilities
    x["icr"] = f.ebit / f.interest_expense
    x["roa"] = f.net_profit / f.total_assets
    x["roe"] = f.net_profit / f.equity
    x["npm"] = f.net_profit / f.revenue
    x["gpm"] = f.gross_profit / f.revenue
    x["loss"] = (f.net_profit < 0).astype(float)
    x["ato"] = f.revenue / f.total_assets
    x["rec_turn"] = f.revenue / f.receivables
    x["inv_turn"] = (f.revenue - f.gross_profit) / f.inventory
    x["ocf_ta"] = f.operating_cash_flow / f.total_assets
    x["ocf_cl"] = f.operating_cash_flow / f.current_liabilities
    x["accrual"] = (f.net_profit - f.operating_cash_flow) / f.total_assets
    x["rev_g"] = f.revenue / f.revenue_prev - 1
    x["np_chg"] = (f.net_profit - f.net_profit_prev) / f.total_assets
    x["ln_ta"] = np.log(f.total_assets)
    x["age"] = (f.year - f.listing_year).astype(float)
    x = x.replace([np.inf, -np.inf], np.nan)
    keep = ["company_id", "company_name", "industry", "year", "risk_label"] + \
           [c for c in ["risk_label_v2", "is_new_company", "is_new_industry"] if c in df] + AUX_FIELDS
    return pd.concat([df[keep], x], axis=1)


class Prep:
    """缺失填补 → 缩尾 → (可选)行业中位数调整 → 标准化；所有统计量只在训练期拟合。"""

    def __init__(self, feats, industry_adj=False, q=(0.01, 0.99)):
        self.feats, self.industry_adj, self.q = list(feats), industry_adj, q

    def fit(self, d):
        X = d[self.feats]
        self.med = X.median()
        Xf = X.fillna(self.med)
        self.lo, self.hi = Xf.quantile(self.q[0]), Xf.quantile(self.q[1])
        Xw = Xf.clip(self.lo, self.hi, axis=1)
        self.cont = [c for c in self.feats if c not in BINARY and c not in AUX_FIELDS]
        if self.industry_adj:
            self.ind_med = Xw[self.cont].groupby(d.industry.values).median()
            self.glob_med = Xw[self.cont].median()
        Z = self._adj(Xw, d.industry)
        self.mu, self.sd = Z.mean(), Z.std(ddof=0).replace(0, 1)
        return self

    def _adj(self, Xw, industry):
        if not self.industry_adj:
            return Xw
        Z = Xw.copy()
        # 训练期没见过的行业（如新能源）没有行业中位数，退回全样本中位数
        m = self.ind_med.reindex(industry.values)
        m = m.fillna(self.glob_med)
        Z[self.cont] = Xw[self.cont].values - m[self.cont].values
        return Z

    def winsorized(self, d):
        return d[self.feats].fillna(self.med).clip(self.lo, self.hi, axis=1)

    def transform(self, d):
        Z = self._adj(self.winsorized(d), d.industry)
        return ((Z - self.mu) / self.sd).values


def make_model(kind, params):
    if kind == "LR":
        return LogisticRegression(C=params["C"], max_iter=5000)
    return RandomForestClassifier(n_estimators=300, max_depth=params["max_depth"],
                                  min_samples_leaf=params["min_samples_leaf"],
                                  random_state=SEED, n_jobs=1)


EXPECTED = {f[0]: f[4] for f in FEATURES} | {"pledge_ratio": "+", "audit_opinion": "+"}


def sign_select(d, feats, C, adj, label="risk_label"):
    """方向约束的逐步剔除（只用训练期）：逻辑回归系数方向与业务预期相反的特征，
    每轮剔除反向最强的一个再重拟合，直到全部同向。记分卡要求“分数为什么高”能讲得通。"""
    fs, dropped = list(feats), []
    while True:
        pp = Prep(fs, adj).fit(d)
        m = LogisticRegression(C=C, max_iter=5000).fit(pp.transform(d), d[label])
        co = dict(zip(fs, m.coef_[0]))
        wrong = {k: abs(v) for k, v in co.items() if (EXPECTED[k] == "+") != (v > 0)}
        if not wrong:
            return fs, dropped
        k = max(wrong, key=wrong.get)
        fs.remove(k)
        dropped.append(k)


def metrics(y, p, thr):
    y = np.asarray(y); p = np.asarray(p)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(AUC=roc_auc_score(y, p), PR_AUC=average_precision_score(y, p),
                Precision=prec, Recall=rec, F1=f1, Accuracy=(tp + tn) / len(y),
                代价=COST_FN * fn + COST_FP * fp, TP=tp, FP=fp, FN=fn, TN=tn, 阈值=thr, 样本数=len(y), 正类数=int(y.sum()))


def cost_curve(y, p, grid=None):
    grid = np.round(np.arange(0.02, 0.981, 0.01), 2) if grid is None else grid
    rows = []
    for t in grid:
        m = metrics(y, p, t)
        rows.append(dict(阈值=t, 代价=m["代价"], FN=m["FN"], FP=m["FP"], Recall=m["Recall"], Precision=m["Precision"]))
    return pd.DataFrame(rows)


def raw_min_threshold(y, p):
    """验证期代价直接取最小（初版做法，保留作对照）。并列时取中点。"""
    cc = cost_curve(y, p)
    mins = cc[cc.代价 == cc.代价.min()].阈值.values
    return float(np.round(np.median(mins), 2))


def best_threshold(y, p):
    """代价阈值（主口径）：先用验证期样本做 Platt 校准 p_cal = σ(a·logit(p)+b)，
    再套用代价推导的理论阈值 p_cal = 1/(1+5) = 1/6，反解回模型原始输出上的阈值。
    只拟合 a、b 两个参数，用到验证期全部样本，不像“直接取代价最小”那样落在阶梯曲线的悬崖边。"""
    y, p = np.asarray(y), np.asarray(p)
    cal = LogisticRegression(C=1e6, max_iter=5000).fit(logit(p).reshape(-1, 1), y)
    a, b = float(cal.coef_[0, 0]), float(cal.intercept_[0])
    best_threshold.last_calibration = (a, b)
    cc = cost_curve(y, p)
    cc["校准后概率"] = 1 / (1 + np.exp(-(a * logit(cc.阈值.values) + b)))
    if a <= 0:   # 模型输出与标签不同向（斜率非正）：“≥阈值即预警”失去意义，校准不可用
        return float("nan"), cc
    thr = float(1 / (1 + np.exp(-(logit(THEORY_THR) - b) / a)))
    return round(thr, 3), cc


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def to_score(lg, thr):
    """记分卡分数：50 分对应代价最优阈值；每 +10 分风险几率翻倍；截断到 0—100。不是违约概率。"""
    return np.clip(BASE_SCORE + PDO / np.log(2) * (lg - logit(thr)), 0, 100)


LEVELS = [  # 等级, 名称, 下限, 上限, 建议动作, 复核频率
    (1, "低风险", 0, 30, "常规监测，纳入正常授信/投前流程", "年度"),
    (2, "较低风险", 30, 40, "常规监测，关注个别指标变化", "半年"),
    (3, "关注", 40, 50, "列入关注名单，分析师复核驱动指标", "季度"),
    (4, "预警", 50, 60, "触发预警：人工复核财报与现金流，授信从严", "季度+专项"),
    (5, "高度预警", 60, 100.01, "优先复核，投前暂缓、授信需风控委员会审议", "月度"),
]


def to_level(score):
    s = np.asarray(score)
    out = np.ones_like(s, dtype=int)
    for lv, _, lo, hi, *_ in LEVELS:
        out[(s >= lo) & (s < hi)] = lv
    return out


def scorecard(d, pp, model, fs, thr):
    """记分卡：分数、等级与逐项分数贡献。
    score = 50 + PDO/ln2 × (b0 + Σ b_j z_j − logit(thr))，每项 PDO/ln2 × b_j z_j 就是特征 j 贡献的分数。"""
    coef, b0, k = model.coef_[0], float(model.intercept_[0]), PDO / np.log(2)
    Z = pp.transform(d)
    pts = Z * coef * k
    lg = b0 + Z @ coef
    base = BASE_SCORE + k * (b0 - logit(thr))
    cols = ["company_id", "company_name", "industry", "year", "risk_label"] + \
           [c for c in ["risk_label_v2", "is_new_company", "is_new_industry"] if c in d]
    sc = d[cols].copy()
    sc["模型输出"] = 1 / (1 + np.exp(-lg))
    sc["风险分"] = to_score(lg, thr)
    sc["等级"] = to_level(sc.风险分)
    sc["预警(≥50分)"] = (sc.风险分 >= BASE_SCORE).astype(int)
    for j, kf in enumerate(fs):
        sc[f"分数贡献_{kf}"] = pts[:, j]
    sc["基准分"] = base
    top = np.argsort(-pts, axis=1)[:, :3]
    sc["Top3驱动"] = ["；".join(f"{FEAT_NAME[fs[i]]}{pts[r, i]:+.1f}分" for i in top[r]) for r in range(len(d))]
    return sc, pts, base


def model_params(pp, model, fs, thr):
    """导出主模型全部参数（页面计算器与人工复核用）。"""
    info = {f[0]: f for f in FEATURES}
    feats = []
    for k, c in zip(fs, model.coef_[0]):
        feats.append(dict(key=k, name=FEAT_NAME[k], category=info[k][2], formula=info[k][3], direction=EXPECTED[k],
                          med=float(pp.med[k]), lo=float(pp.lo[k]), hi=float(pp.hi[k]),
                          mu=float(pp.mu[k]), sd=float(pp.sd[k]), coef=float(c), binary=k in BINARY))
    out = dict(features=feats, intercept=float(model.intercept_[0]), threshold=float(thr),
               logit_threshold=float(logit(thr)), pdo=PDO, base=BASE_SCORE, industry_adj=bool(pp.industry_adj),
               levels=[dict(level=l, name=n, min=lo, max=min(hi, 100), action=a, review=f) for l, n, lo, hi, a, f in LEVELS])
    if pp.industry_adj:
        out["industry_median"] = {i: {k: float(v) for k, v in r.items() if k in fs} for i, r in pp.ind_med.iterrows()}
        out["global_median"] = {k: float(v) for k, v in pp.glob_med.items() if k in fs}
    return out
