# -*- coding: utf-8 -*-
# 《人工智能工具应用实践》期末大作业 · 题目E · 第一、二步（v1：原始 80 家、原标签口径）
# 作者：作者信息见提交材料
# 内容：描述性统计 → 滚动验证（逻辑回归 / 随机森林 × 有无行业标准化）→ 代价阈值 → 敏感性分析
#       → 全局驱动与个案解释 → 分数与等级 → 手算对账（脚本侧数值）
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from common import *

warnings.filterwarnings("ignore")
V = OUT / "v1"
FOLDS = [("折1（验证）", [2023], [2024]), ("折2（测试）", [2023, 2024], [2025])]
GRID = {"LR": [{"C": c} for c in [0.03, 0.1, 0.3, 1, 3]],
        "RF": [{"max_depth": m, "min_samples_leaf": l} for m in [2, 3, 4] for l in [3, 5, 10]]}
MODEL_CN = {"LR": "逻辑回归", "RF": "随机森林"}


def fit_predict(d, feats, kind, params, adj, tr, te, label="risk_label"):
    a, b = d[d.year.isin(tr)], d[d.year.isin(te)]
    fs, dropped = sign_select(a, feats, params["C"], adj, label) if kind == "LR" else (list(feats), [])
    pp = Prep(fs, adj).fit(a)
    m = make_model(kind, params).fit(pp.transform(a), a[label])
    return pp, m, b, m.predict_proba(pp.transform(b))[:, 1], fs, dropped


def walk_forward(d, feats, kind, adj, label="risk_label", params=None):
    """折1 选超参数与阈值；折2 用同一超参数、同一阈值在测试期评估一次。"""
    if params is None:   # 只看折1验证期 AUC 选超参数，不看测试期
        scores = []
        for pr in GRID[kind]:
            _, _, b, p, _, _ = fit_predict(d, feats, kind, pr, adj, *FOLDS[0][1:], label)
            scores.append(roc_auc_score(b[label], p))
        params = GRID[kind][int(np.argmax(scores))]
    out = {}
    for name, tr, te in FOLDS:
        pp, m, b, p, fs, dropped = fit_predict(d, feats, kind, params, adj, tr, te, label)
        out[name] = dict(pp=pp, model=m, data=b, p=p, y=b[label].values, feats=fs, dropped=dropped)
    thr, cc = best_threshold(out["折1（验证）"]["y"], out["折1（验证）"]["p"])
    return params, thr, cc, out


def describe(raw, d):
    rows = []
    miss = raw.drop(columns=[c for c in raw if c.startswith("flag_") or c == "risk_label_v2"]).isna()
    # 缺失率按原始文件统计（清洗前）
    src = pd.read_csv(ROOT / "01_数据" / "原始数据" / "financial_panel.csv", encoding="utf-8-sig")
    for c in src.columns:
        rows.append(dict(字段=c, 缺失数=int(src[c].isna().sum()), 缺失率=src[c].isna().mean()))
    t1 = pd.DataFrame(rows)
    bal = d.groupby("year").risk_label.agg(样本数="count", 正类数="sum", 正类占比="mean").reset_index()
    bal.loc[len(bal)] = ["合计", len(d), int(d.risk_label.sum()), d.risk_label.mean()]
    bal["负正比"] = (bal.样本数 - bal.正类数) / bal.正类数
    bal["全判0的Accuracy"] = 1 - bal.正类占比
    t1.to_csv(V / "表1a_缺失统计_原始文件.csv", index=False, encoding="utf-8-sig")
    bal.to_csv(V / "表1b_类别不平衡.csv", index=False, encoding="utf-8-sig")
    desc = d.groupby("risk_label")[FEAT_KEYS].median().T
    desc.columns = ["中位数_未警示(0)", "中位数_被警示(1)"]
    desc.insert(0, "特征", [FEAT_NAME[k] for k in desc.index])
    desc["单变量AUC"] = [roc_auc_score(d.risk_label[d[k].notna()], d[k].dropna()) for k in FEAT_KEYS]
    desc["缺失数"] = d[FEAT_KEYS].isna().sum().values
    desc.to_csv(V / "表2_描述性统计_按标签.csv", encoding="utf-8-sig")
    ind = d.groupby("industry").agg(公司数=("company_id", "nunique"), 正类占比=("risk_label", "mean"),
                                    资产负债率中位数=("lev", "median"), 流动比率中位数=("cur", "median"),
                                    资产规模中位数_ln=("ln_ta", "median"), 总资产周转率中位数=("ato", "median"))
    ind.to_csv(V / "表3_行业差异.csv", encoding="utf-8-sig")
    return t1, bal, desc, ind


def main():
    V.mkdir(parents=True, exist_ok=True)
    raw = load("v1")
    d = make_features(raw)
    d.to_csv(V / "特征面板_v1.csv", index=False, encoding="utf-8-sig")
    describe(raw, d)

    # 特征清单（指标口径卡）
    card = pd.DataFrame(FEATURES, columns=["特征名", "中文名", "类别", "计算公式", "预期方向"])
    card["缺失处理"] = card.特征名.map(lambda k: "分母字段缺失时为空，用训练期中位数填补（不用0）"
                                  if k in ["cur", "quick", "cash_cl", "icr", "ocf_cl", "rev_g"] else "无缺失")
    card["异常值处理"] = "按训练期1%/99%分位数缩尾"
    card.to_csv(ROOT / "02_分析" / "指标口径卡.csv", index=False, encoding="utf-8-sig")

    # ---- 主实验：2 种模型 × 有无行业标准化 ----
    feats = FEAT_KEYS
    rec, runs = [], {}
    for kind in ["LR", "RF"]:
        for adj in [False, True]:
            params, thr, cc, out = walk_forward(d, feats, kind, adj)
            runs[(kind, adj)] = (params, thr, cc, out)
            for fold, r in out.items():
                for tname, t in [("代价阈值", thr), ("默认0.5", 0.5)]:
                    m = metrics(r["y"], r["p"], t)
                    rec.append(dict(模型=MODEL_CN[kind], 行业标准化="是" if adj else "否", 超参数=json.dumps(params),
                                    折=fold, 阈值口径=tname, **m))
    rec = pd.DataFrame(rec)
    pr_rows = []   # 逐条预测明细（画 ROC/PR 曲线、任取一点回到明细）
    for (kind, adj), (pr, t, _, o) in runs.items():
        for fold, r in o.items():
            pr_rows.append(pd.DataFrame(dict(模型=MODEL_CN[kind], 行业标准化="是" if adj else "否", 折=fold, 阈值=t,
                                             company_id=r["data"].company_id.values, year=r["data"].year.values,
                                             y=r["y"], p=r["p"])))
    pd.concat(pr_rows).to_csv(V / "预测明细_v1.csv", index=False, encoding="utf-8-sig")
    rec.to_csv(V / "表5b_滚动验证明细.csv", index=False, encoding="utf-8-sig")

    # 主模型选择：只看折1验证期（AUC 为主，代价为辅），不看测试期
    sel = rec[(rec.折 == "折1（验证）") & (rec.阈值口径 == "代价阈值")].sort_values(["AUC", "代价"], ascending=[False, True])
    best = sel.iloc[0]
    main_key = ({"逻辑回归": "LR", "随机森林": "RF"}[best.模型], best.行业标准化 == "是")
    params, thr, cc, out = runs[main_key]
    cc.to_csv(V / "表6_阈值代价曲线_验证期.csv", index=False, encoding="utf-8-sig")
    test = out["折2（测试）"]
    cc_test = cost_curve(test["y"], test["p"])
    cc_test.to_csv(V / "表6b_阈值代价曲线_测试期_仅展示.csv", index=False, encoding="utf-8-sig")

    # 模板格式的模型评估记录（测试期，代价阈值）
    tpl = []
    for (kind, adj), (pr, t, _, o) in runs.items():
        m = metrics(o["折2（测试）"]["y"], o["折2（测试）"]["p"], t)
        mv = metrics(o["折1（验证）"]["y"], o["折1（验证）"]["p"], t)
        tpl.append({"模型": MODEL_CN[kind] + ("+行业标准化" if adj else ""),
                    "切分方式": "滚动验证：折1 训练2023→验证2024；折2 训练2023-2024→测试2025",
                    "特征集": f"候选{len(feats)}个（不含审计意见、质押比例）；实际入模 折1 {len(o['折1（验证）']['feats'])} 个、"
                              f"折2 {len(o['折2（测试）']['feats'])} 个" + ("（方向约束剔除）" if kind == "LR" else ""),
                    "AUC": round(m["AUC"], 4), "Recall": round(m["Recall"], 4), "Precision": round(m["Precision"], 4),
                    "F1": round(m["F1"], 4), "阈值": t,
                    "备注": f"超参数{pr}按折1验证期AUC选；阈值=折1验证期Platt校准后取理论值1/6；验证期AUC={mv['AUC']:.3f}；"
                            f"{'主模型' if (kind, adj) == main_key else '对照'}"})
    pd.DataFrame(tpl).to_csv(V / "表5_模型评估记录.csv", index=False, encoding="utf-8-sig")

    # 混淆矩阵：主模型测试期，代价阈值 vs 0.5 vs 理论 1/6
    cm = []
    thr_raw = raw_min_threshold(out["折1（验证）"]["y"], out["折1（验证）"]["p"])
    for nm, t in [("代价阈值（验证期Platt校准后取1/6，主口径）", thr), ("验证期代价直接取最小（初版）", thr_raw),
                  ("理论阈值1/6（假设概率已校准）", THEORY_THR), ("默认0.5", 0.5)]:
        for fold in out:
            m = metrics(out[fold]["y"], out[fold]["p"], t)
            cm.append(dict(阈值口径=nm, 折=fold, **{k: m[k] for k in ["阈值", "TP", "FP", "FN", "TN", "Recall", "Precision", "F1", "Accuracy", "代价"]}))
    pd.DataFrame(cm).to_csv(V / "表7_混淆矩阵.csv", index=False, encoding="utf-8-sig")

    # 行业标准化对照
    ab = rec[(rec.阈值口径 == "代价阈值")][["模型", "行业标准化", "折", "AUC", "PR_AUC", "Recall", "Precision", "F1", "代价", "阈值"]]
    ab.to_csv(V / "表8_行业标准化对照.csv", index=False, encoding="utf-8-sig")

    # 敏感性分析：把泄漏排查中“不进主模型”的字段加回去会怎样（只作参考，不进入主模型）
    sens = []
    kind, adj = main_key
    for nm, fs in [("主特征", feats), ("+质押比例", feats + ["pledge_ratio"]),
                   ("+审计意见", feats + ["audit_opinion"]), ("+两者", feats + AUX_FIELDS)]:
        pr, t, _, o = walk_forward(d, fs, kind, adj)
        mv = metrics(o["折1（验证）"]["y"], o["折1（验证）"]["p"], t)
        mt = metrics(o["折2（测试）"]["y"], o["折2（测试）"]["p"], t)
        sens.append(dict(特征集=nm, 超参数=json.dumps(pr), 阈值=t, 验证期AUC=mv["AUC"], 测试期AUC=mt["AUC"],
                         测试期Recall=mt["Recall"], 测试期Precision=mt["Precision"], 测试期F1=mt["F1"], 测试期代价=mt["代价"]))
    pd.DataFrame(sens).to_csv(V / "表9_敏感性分析_辅助字段.csv", index=False, encoding="utf-8-sig")

    # ---- 可解释性：主模型（折2，训练2023-2024）----
    pp, model, fs = test["pp"], test["model"], test["feats"]
    coef = pd.Series(model.coef_[0], index=fs)
    b0 = float(model.intercept_[0])
    rf_pr, _, _, rf_out = runs[("RF", False)]
    rfm = rf_out["折2（测试）"]
    perm = permutation_importance(rfm["model"], rfm["pp"].transform(rfm["data"]), rfm["y"], scoring="roc_auc",
                                  n_repeats=30, random_state=SEED)
    perm_s = pd.Series(perm.importances_mean, index=rfm["feats"])
    c_all = coef.reindex(feats)
    glob = pd.DataFrame({"特征": feats, "中文名": [FEAT_NAME[k] for k in feats], "类别": [f[2] for f in FEATURES],
                         "主模型": np.where(c_all.notna(), "入选", "剔除：训练期系数方向与预期相反"),
                         "标准化系数": c_all.values, "系数绝对值": c_all.abs().values,
                         "预期方向": [f[4] for f in FEATURES],
                         "实际方向": np.where(c_all.isna(), "", np.where(c_all > 0, "+", "-")),
                         "每1个标准差对应分数": c_all.values * PDO / np.log(2),
                         "随机森林置换重要性_测试期AUC下降": perm_s.reindex(feats).values})
    glob = glob.sort_values("系数绝对值", ascending=False, na_position="last")
    glob["逻辑回归排名"] = glob.系数绝对值.rank(ascending=False, method="first")
    glob["随机森林排名"] = glob.随机森林置换重要性_测试期AUC下降.rank(ascending=False, method="first").astype(int)
    glob.to_csv(V / "表10_全局驱动因素.csv", index=False, encoding="utf-8-sig")

    # 分数与驱动分解（公式见 common.scorecard）
    sc, pts, base = scorecard(d, pp, model, fs, thr)
    sc.insert(5, "样本", np.where(d.year == 2025, "测试期", "训练期"))
    sc.to_csv(V / "表13_记分卡结果_v1.csv", index=False, encoding="utf-8-sig")
    # 分数直接由模型输出换算，核对一次
    assert np.allclose(sc.模型输出[d.year == 2025], test["p"]), "分数换算与模型输出不一致"

    # 等级映射检验：各等级实际警示率（测试期 + 全部）
    lv = []
    for (lvl, name, lo, hi, act, freq) in LEVELS:
        for scope, mask in [("测试期2025", sc.样本 == "测试期"), ("全部三年", sc.样本.notna())]:
            s = sc[mask & (sc.等级 == lvl)]
            lv.append(dict(等级=lvl, 名称=name, 分数下限=lo, 分数上限=min(hi, 100), 范围=scope, 公司年数=len(s),
                           实际被警示数=int(s.risk_label.sum()), 实际警示率=s.risk_label.mean() if len(s) else np.nan,
                           建议动作=act, 复核频率=freq))
    pd.DataFrame(lv).to_csv(V / "表12_风险等级映射.csv", index=False, encoding="utf-8-sig")

    # 个案选择（规则固定，测试期 2025、报表字段无缺失）：
    # A = 被警示且被预警、分数最高；B = 被警示但漏判中分数最高（无漏判则取误判中分数最高）；C = 未警示公司中分数最接近其中位数
    t25 = sc[(sc.year == 2025) & (raw.loc[sc.index, ["current_assets", "current_liabilities", "interest_expense"]].notna().all(1))]
    A = t25[(t25.risk_label == 1) & (t25["预警(≥50分)"] == 1)].风险分.idxmax()
    fn = t25[(t25.risk_label == 1) & (t25["预警(≥50分)"] == 0)]
    B = fn.风险分.idxmax() if len(fn) else t25[(t25.risk_label == 0) & (t25["预警(≥50分)"] == 1)].风险分.idxmax()
    tn = t25[t25.risk_label == 0]
    C = (tn.风险分 - tn.风险分.median()).abs().idxmin()
    cases = [("A 高风险命中", A), ("B 漏判/误判", B), ("C 典型未警示", C)]
    case = []
    for tag, i in cases:
        r = sc.loc[i]
        order = np.argsort(-pts[i])
        row = dict(个案=tag, 公司=r.company_id, 名称=r.company_name, 行业=r.industry, 年度=2025,
                   风险分=round(r.风险分, 1), 等级=int(r.等级), 实际标签=int(r.risk_label), 基准分=round(base, 2))
        for n, j in enumerate(order[:3], 1):
            k = fs[j]
            row[f"驱动{n}"] = FEAT_NAME[k]
            row[f"驱动{n}_取值"] = d.loc[i, k]
            row[f"驱动{n}_训练期中位数"] = pp.med[k]
            row[f"驱动{n}_分数"] = round(pts[i, j], 2)
        row["最大减分项"] = FEAT_NAME[fs[order[-1]]]
        row["最大减分项_取值"] = d.loc[i, fs[order[-1]]]
        row["最大减分项_分数"] = round(pts[i, order[-1]], 2)
        case.append(row)
    pd.DataFrame(case).to_csv(V / "表11_个案解释.csv", index=False, encoding="utf-8-sig")

    # 手算对账（脚本侧）：3 家个案公司 2025 年的 6 个指标（偿债、盈利、营运各 2 个），列出分子分母原值
    HAND = {"lev": ("total_liabilities", "total_assets"), "cur": ("current_assets", "current_liabilities"),
            "roa": ("net_profit", "total_assets"), "npm": ("net_profit", "revenue"),
            "ato": ("revenue", "total_assets"), "rec_turn": ("revenue", "receivables")}
    hc = []
    for tag, i in cases:
        r = raw.loc[i]
        for k, (num, den) in HAND.items():
            hc.append(dict(个案=tag, 公司=r.company_id, 年度=int(r.year), 指标=FEAT_NAME[k],
                           公式=dict((x[0], x[3]) for x in FEATURES)[k], 分子字段=num, 分子值=r[num],
                           分母字段=den, 分母值=r[den], 脚本值=round(float(d.loc[i, k]), 6)))
    pd.DataFrame(hc).to_csv(V / "表14_手算对账_脚本侧.csv", index=False, encoding="utf-8-sig")

    # 主模型参数（供页面与复核）
    json.dump(model_params(pp, model, fs, thr), open(V / "主模型参数_v1.json", "w"), ensure_ascii=False, indent=1)
    best_threshold(out["折1（验证）"]["y"], out["折1（验证）"]["p"])
    cal_a, cal_b = best_threshold.last_calibration   # 主模型的 Platt 校准参数（阈值推导可复算）
    meta = dict(main_model=dict(kind=main_key[0], industry_adj=main_key[1], params=params, threshold=thr,
                                intercept=b0, platt_a=cal_a, platt_b=cal_b, features=fs, dropped=test["dropped"], fold1_dropped=out["折1（验证）"]["dropped"], theory_threshold=THEORY_THR, pdo=PDO, base=BASE_SCORE),
                test=metrics(test["y"], test["p"], thr), rf_params=rf_pr)
    json.dump(meta, open(V / "主模型摘要_v1.json", "w"), ensure_ascii=False, indent=1, default=float)
    print("主模型：", main_key, params, "阈值", thr)
    print(pd.DataFrame(tpl)[["模型", "AUC", "Recall", "Precision", "F1", "阈值"]].to_string())
    print(pd.DataFrame(sens).round(3).to_string())
    print(glob[["中文名", "主模型", "标准化系数", "随机森林排名"]].round(3).to_string())
    print(pd.DataFrame(case).T.to_string())


if __name__ == "__main__":
    main()
