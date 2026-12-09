# -*- coding: utf-8 -*-
# 《人工智能工具应用实践》期末大作业 · 题目E · 第三步（v2：响应变更单 CR-E-01）
# 作者：作者信息见提交材料
# 变更一：新增 20 家公司（E081—E100，含未见行业）；变更二：标签新口径（连续两年被警示只计首次）。
# 原则：沿用 v1 的特征口径与超参数（不为新数据重新调参），阈值仍按验证期“校准 + 1/6”推导。
import json
import warnings
import numpy as np
import pandas as pd
from common import *
from model_v1 import fit_predict, FOLDS

warnings.filterwarnings("ignore")
V2 = OUT / "v2"
META1 = json.load(open(OUT / "v1" / "主模型摘要_v1.json", encoding="utf-8"))
C = META1["main_model"]["params"]["C"]
PARAMS = {"C": C}


def wf(d, label, adj=False, feats=FEAT_KEYS):
    """滚动验证（固定超参数）：折1 推阈值，折2 测试。返回阈值与两折结果。"""
    out = {}
    for name, tr, te in FOLDS:
        pp, m, b, p, fs, dropped = fit_predict(d, feats, "LR", PARAMS, adj, tr, te, label)
        out[name] = dict(pp=pp, model=m, data=b, p=p, y=b[label].values, feats=fs, dropped=dropped)
    thr, _ = best_threshold(out["折1（验证）"]["y"], out["折1（验证）"]["p"])
    return thr, out


def row(scen, desc, thr, out, extra=None):
    mv = metrics(out["折1（验证）"]["y"], out["折1（验证）"]["p"], thr)
    mt = metrics(out["折2（测试）"]["y"], out["折2（测试）"]["p"], thr)
    r = dict(场景=scen, 说明=desc, 阈值=thr, 入选特征数=len(out["折2（测试）"]["feats"]),
             验证期AUC=mv["AUC"], 测试期AUC=mt["AUC"], 测试期PR_AUC=mt["PR_AUC"], 测试期Recall=mt["Recall"],
             测试期Precision=mt["Precision"], 测试期F1=mt["F1"], 测试期代价=mt["代价"],
             TP=mt["TP"], FP=mt["FP"], FN=mt["FN"], TN=mt["TN"], 测试样本=mt["样本数"], 测试正类=mt["正类数"])
    r.update(extra or {})
    return r


def sub_metrics(y, p, thr, name):
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= thr).astype(int)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
    return dict(子样本=name, 样本数=len(y), 正类数=int(y.sum()), AUC=auc,
                Recall=tp / (tp + fn) if tp + fn else np.nan, Precision=tp / (tp + fp) if tp + fp else np.nan,
                误判FP=fp, 漏判FN=fn, 预警率=pred.mean(), 代价=COST_FN * fn + COST_FP * fp)


def main():
    V2.mkdir(parents=True, exist_ok=True)
    d1 = make_features(load("v1"))
    raw2 = load("v2")
    d2 = make_features(raw2)
    # 上一年标签 = 第 t 年是否已处于风险警示状态（公开的监管状态，预测时点已知）。
    # 只用来划定“首次警示”模型的适用人群（风险集），不作为模型特征。2023 年无上一年记录，按未警示处理。
    d2["上年已警示"] = raw2.groupby("company_id").risk_label.shift(1).fillna(0).astype(int).values
    d2.to_csv(V2 / "特征面板_v2.csv", index=False, encoding="utf-8-sig")

    # ---- 标签口径变化 ----
    lab = []
    for nm, d in [("原80家", d1), ("合并100家", d2)]:
        for y in [2023, 2024, 2025, "合计"]:
            s = d if y == "合计" else d[d.year == y]
            lab.append(dict(样本=nm, 年度=y, 记录数=len(s), 旧口径正类=int(s.risk_label.sum()),
                            新口径正类=int(s.risk_label_v2.sum()), 受影响=int((s.risk_label != s.risk_label_v2).sum()),
                            旧口径正类占比=s.risk_label.mean(), 新口径正类占比=s.risk_label_v2.mean()))
    pd.DataFrame(lab).to_csv(V2 / "表17_标签口径变化.csv", index=False, encoding="utf-8-sig")

    # ---- 四个场景：分离“新增公司”与“标签口径”各自的影响 ----
    rows, runs = [], {}
    for scen, desc, d, label in [
        ("S0 v1基线", "原80家 + 旧口径（=v1 主模型）", d1, "risk_label"),
        ("S1 只加新公司", "合并100家 + 旧口径", d2, "risk_label"),
        ("S2 只改标签", "原80家 + 新口径", d1, "risk_label_v2"),
        ("S3 v2完整", "合并100家 + 新口径（v2 主模型）", d2, "risk_label_v2"),
        ("S4 v2剔除新行业", "合并100家去掉未见行业5家 + 新口径", d2[d2.is_new_industry == 0], "risk_label_v2"),
    ]:
        thr, out = wf(d, label)
        runs[scen] = (thr, out, d, label)
        rows.append(row(scen, desc, thr, out))
    tab15 = pd.DataFrame(rows)
    tab15.to_csv(V2 / "表15_变更前后性能对比.csv", index=False, encoding="utf-8-sig")

    # ---- 外推检验：v1 主模型（只见过原 80 家、旧口径）直接给 20 家新公司打分 ----
    thr1, out1 = runs["S0 v1基线"][:2]
    m1 = out1["折2（测试）"]
    new = d2[d2.is_new_company == 1]
    p_new = m1["model"].predict_proba(m1["pp"].transform(new))[:, 1]
    ext = []
    for nm, mask in [("新公司全部三年(60行)", np.ones(len(new), bool)), ("新公司2025年(20行)", (new.year == 2025).values),
                     ("新公司中未见行业(15行)", (new.is_new_industry == 1).values),
                     ("新公司中已有行业(45行)", (new.is_new_industry == 0).values)]:
        for lb in ["risk_label", "risk_label_v2"]:
            r = sub_metrics(new[lb].values[mask], p_new[mask], thr1, nm)
            r["标签口径"] = "旧" if lb == "risk_label" else "新"
            ext.append(r)
    r = sub_metrics(m1["y"], m1["p"], thr1, "对照：原80家2025年测试期")
    r["标签口径"] = "旧"
    ext.append(r)
    pd.DataFrame(ext).to_csv(V2 / "表16a_外推检验_v1模型打新公司.csv", index=False, encoding="utf-8-sig")
    # 新公司与原样本的分布差异（解释外推误差来源）
    old = d2[d2.is_new_company == 0]
    shift = pd.DataFrame({"特征": [FEAT_NAME[k] for k in FEAT_KEYS], "原80家中位数": old[FEAT_KEYS].median().values,
                          "新20家中位数": new[FEAT_KEYS].median().values,
                          "新能源中位数": new[new.industry == "新能源"][FEAT_KEYS].median().values})
    shift.to_csv(V2 / "表16b_新旧样本分布差异.csv", index=False, encoding="utf-8-sig")

    # ---- v2 主模型测试期分组表现（含新行业 vs 不含）----
    thr2, out2, _, _ = runs["S3 v2完整"]
    t = out2["折2（测试）"]
    td = t["data"]
    grp = [sub_metrics(t["y"], t["p"], thr2, "全部100家")]
    for nm, mask in [("原80家", td.is_new_company == 0), ("新20家", td.is_new_company == 1),
                     ("未见行业5家", td.is_new_industry == 1), ("其余95家", td.is_new_industry == 0)]:
        grp.append(sub_metrics(t["y"][mask.values], t["p"][mask.values], thr2, nm))
    pd.DataFrame(grp).to_csv(V2 / "表16c_v2测试期分组表现.csv", index=False, encoding="utf-8-sig")

    # ---- 诊断：新公司的“上年营业收入/上年净利润”与本面板上一年数值不一致 ----
    #      主口径沿用年报披露的上年比较数（预测时点可得）；这里换成面板上一年数值重跑，看是否是性能下降的原因
    lag_r = raw2.groupby("company_id").revenue.shift(1)
    lag_n = raw2.groupby("company_id").net_profit.shift(1)
    nw = (raw2.is_new_company == 1) & lag_r.notna()
    agree = pd.Series(np.isclose(raw2.revenue_prev[nw], lag_r[nw], rtol=1e-6))
    alt = raw2.copy()
    alt.loc[nw, "revenue_prev"], alt.loc[nw, "net_profit_prev"] = lag_r[nw], lag_n[nw]
    da = make_features(alt)
    thr_a, out_a = wf(da, "risk_label_v2")
    diag = pd.DataFrame([row("S3 主口径", "上年比较数取自年报披露值", *runs["S3 v2完整"][:2]),
                         row("S3 诊断", "新公司上年比较数改用面板上一年数值", thr_a, out_a)])
    diag["新公司可核对行数"] = int(nw.sum())
    diag["与面板上一年一致行数"] = int(agree.sum())
    diag.to_csv(V2 / "表16e_诊断_新公司上年比较数.csv", index=False, encoding="utf-8-sig")

    # ---- 应对方案（不改超参数，只改“用什么数据校准 / 加什么信息 / 管到哪里”）----
    resp = [row("基准", "v2 主模型（S3）", thr2, out2)]
    # R1 分群重新校准：v1 模型系数不动；原公司沿用 v1 阈值，新公司用它们 2023—2024 年记录（v1 模型没见过）、
    #    按新口径重新做“校准 + 1/6”推出自己的阈值；在 2025 年全部 100 家上评估
    h = new[new.year.isin([2023, 2024])]
    p_h = m1["model"].predict_proba(m1["pp"].transform(h))[:, 1]
    thr_new, _ = best_threshold(h.risk_label_v2.values, p_h)
    cal_a, cal_b = best_threshold.last_calibration
    t25 = d2[d2.year == 2025]
    p25 = m1["model"].predict_proba(m1["pp"].transform(t25))[:, 1]
    y25 = t25.risk_label_v2.values

    def mrow(scen, desc, thr, nfeat, m, pop, **extra):
        r = dict(场景=scen, 说明=desc, 评估人群=pop, 阈值=thr, 入选特征数=nfeat)
        if m is not None:
            r.update(测试期AUC=m["AUC"], 测试期PR_AUC=m["PR_AUC"], 测试期Recall=m["Recall"], 测试期Precision=m["Precision"],
                     测试期F1=m["F1"], 测试期代价=m["代价"], TP=m["TP"], FP=m["FP"], FN=m["FN"], TN=m["TN"],
                     测试样本=m["样本数"], 测试正类=m["正类数"])
        r.update(extra)
        return r

    # 对照：v1 模型 + v1 阈值原样用于 100 家（不做任何应对）
    resp.append(mrow("R0 不应对", "v1 模型与阈值原样用于 100 家（新口径评估）", thr1, len(m1["feats"]),
                     metrics(y25, p25, thr1), "2025年全部100家"))
    if np.isnan(thr_new):
        resp.append(mrow("R1 分群重新校准", f"校准失败：新公司 2023—2024 年 {len(h)} 条记录上 Platt 斜率 a={cal_a:.3f}≤0、"
                         f"截距 b={cal_b:.3f}，v1 分数与标签不同向，“≥阈值即预警”无法反解；R1 不可用，新公司只能沿用 v1 阈值（即 R0）",
                         np.nan, len(m1["feats"]), None, "2025年全部100家", 校准斜率a=cal_a, 校准截距b=cal_b))
    else:
        thr_vec = np.where(t25.is_new_company == 1, thr_new, thr1)
        pred = (p25 >= thr_vec).astype(int)
        tp, fp = int(((pred == 1) & (y25 == 1)).sum()), int(((pred == 1) & (y25 == 0)).sum())
        fn, tn = int(((pred == 0) & (y25 == 1)).sum()), int(((pred == 0) & (y25 == 0)).sum())
        resp.append(dict(场景="R1 分群重新校准", 说明=f"原公司阈值 {thr1}，新公司重校准阈值 {thr_new}", 评估人群="2025年全部100家",
                         阈值=f"{thr1}/{thr_new}", 入选特征数=len(m1["feats"]), 测试期代价=COST_FN * fn + COST_FP * fp,
                         TP=tp, FP=fp, FN=fn, TN=tn, 校准斜率a=cal_a, 校准截距b=cal_b))
    # R2 增加行业信息：行业中位数调整（训练期估计；训练期未出现的行业退回全样本中位数）
    thr_r2, out_r2 = wf(d2, "risk_label_v2", adj=True)
    resp.append(row("R2 行业标准化", "v2 + 行业中位数调整（新能源、建筑业用自身训练期数据）", thr_r2, out_r2))
    # R3 缩小适用范围：未见行业不自动打分，转人工复核；模型只对已覆盖行业出结论
    thr_r3, out_r3, _, _ = runs["S4 v2剔除新行业"]
    n_manual = int((td.is_new_industry == 1).sum())
    resp.append(row("R3 缩小适用范围", f"未见行业转人工复核（测试期 {n_manual} 家），模型只覆盖其余行业", thr_r3, out_r3,
                    {"转人工复核数": n_manual}))
    # R4 按风险集划定适用范围：新口径只算“首次”警示，上一年已被警示的公司本年新标签按定义必为 0，
    #    财报却仍然很差，模型无从区分；只对上一年未被警示的公司预测首次警示，已警示公司按监管状态管理
    rs = d2[d2.上年已警示 == 0]
    thr_r4, out_r4 = wf(rs, "risk_label_v2")
    n_st = int(((d2.year == 2025) & (d2.上年已警示 == 1)).sum())
    resp.append(row("R4 风险集", f"只对上一年未被警示的公司预测首次警示（测试期排除已警示 {n_st} 家）", thr_r4, out_r4,
                    {"转人工复核数": 0}))
    thr_f, out_f = wf(rs[rs.is_new_industry == 0], "risk_label_v2")
    n_new25 = int(((rs.year == 2025) & (rs.is_new_industry == 1)).sum())
    resp.append(row("R3+R4 组合（v2 最终）", f"风险集 + 未见行业转人工复核（测试期 {n_new25} 家）", thr_f, out_f,
                    {"转人工复核数": n_new25}))
    # 同人群对照：代价 57（100 家）与 33（69 家）覆盖人群不同，不能直接比较；在同一 69 家适用池上复算 R0 与 S3
    pool = d2[(d2.year == 2025) & (d2.上年已警示 == 0) & (d2.is_new_industry == 0)]
    yp = pool.risk_label_v2.values
    resp.append(mrow("同人群对照 R0", "v1 模型与 v1 阈值，只在 v2 最终适用池上评估", thr1, len(m1["feats"]),
                     metrics(yp, m1["model"].predict_proba(m1["pp"].transform(pool))[:, 1], thr1), f"2025年适用池{len(pool)}家"))
    o3 = runs["S3 v2完整"][1]["折2（测试）"]
    resp.append(mrow("同人群对照 S3", "v2 直接重跑的模型与阈值，只在 v2 最终适用池上评估", runs["S3 v2完整"][0], len(o3["feats"]),
                     metrics(yp, o3["model"].predict_proba(o3["pp"].transform(pool))[:, 1], runs["S3 v2完整"][0]),
                     f"2025年适用池{len(pool)}家"))
    POP = {"基准": "2025年全部100家", "R2 行业标准化": "2025年全部100家", "R3 缩小适用范围": "2025年去未见行业95家",
           "R4 风险集": "2025年风险集73家", "R3+R4 组合（v2 最终）": f"2025年适用池{len(pool)}家"}
    for r in resp:
        r.setdefault("评估人群", POP.get(r["场景"], ""))
        if not r["评估人群"]:
            r["评估人群"] = POP.get(r["场景"], "")
    pd.DataFrame(resp).to_csv(V2 / "表18_应对方案效果.csv", index=False, encoding="utf-8-sig")
    tf = out_f["折2（测试）"]
    fin = [sub_metrics(tf["y"], tf["p"], thr_f, "v2最终模型适用范围内")]
    for nm, mask in [("其中原公司", tf["data"].is_new_company == 0), ("其中新公司(已有行业)", tf["data"].is_new_company == 1)]:
        fin.append(sub_metrics(tf["y"][mask.values], tf["p"][mask.values], thr_f, nm))
    pd.DataFrame(fin).to_csv(V2 / "表16d_v2最终模型分组表现.csv", index=False, encoding="utf-8-sig")

    # ---- v2 主模型的记分卡结果与参数（页面使用）----
    # 页面使用 v2 最终模型（R3+R4），对全部 300 条记录打分，并标注适用范围
    pp, model, fs = tf["pp"], tf["model"], tf["feats"]
    sc, pts, base = scorecard(d2, pp, model, fs, thr_f)
    sc.insert(5, "样本", np.where(d2.year == 2025, "测试期", "训练期"))
    sc.insert(6, "适用范围", np.select([d2.is_new_industry == 1, d2.上年已警示 == 1],
                                    ["未见行业：转人工复核，分数仅供参考", "上年已处于警示：按监管状态管理，不做首次预警"],
                                    "适用"))
    sc.loc[sc.适用范围 != "适用", "样本"] = "适用范围外"
    sc.to_csv(V2 / "表19_记分卡结果_v2.csv", index=False, encoding="utf-8-sig")
    inn = (sc.适用范围 == "适用") & (d2.year == 2025)
    assert np.allclose(sc.loc[inn, "模型输出"].values, tf["p"])
    json.dump(model_params(pp, model, fs, thr_f), open(V2 / "主模型参数_v2.json", "w"), ensure_ascii=False, indent=1)
    thr2, t = thr_f, tf
    lv = []
    for (lvl, name, lo, hi, act, freq) in LEVELS:
        for scope, mask in [("测试期2025(适用范围内)", sc.样本 == "测试期"), ("全部三年(适用范围内)", sc.适用范围 == "适用")]:
            s = sc[mask & (sc.等级 == lvl)]
            lv.append(dict(等级=lvl, 名称=name, 范围=scope, 公司年数=len(s),
                           新口径警示数=int(s.risk_label_v2.sum()), 新口径警示率=s.risk_label_v2.mean() if len(s) else np.nan,
                           旧口径警示数=int(s.risk_label.sum()), 旧口径警示率=s.risk_label.mean() if len(s) else np.nan))
    pd.DataFrame(lv).to_csv(V2 / "表20_风险等级映射_v2.csv", index=False, encoding="utf-8-sig")
    # v1 与 v2 同一批个案的对比
    cases = pd.read_csv(OUT / "v1" / "表11_个案解释.csv", encoding="utf-8-sig")
    s1 = pd.read_csv(OUT / "v1" / "表13_记分卡结果_v1.csv", encoding="utf-8-sig")
    cmp = []
    for _, c in cases.iterrows():
        a = s1[(s1.company_id == c.公司) & (s1.year == 2025)].iloc[0]
        b = sc[(sc.company_id == c.公司) & (sc.year == 2025)].iloc[0]
        cmp.append(dict(个案=c.个案, 公司=c.公司, v1风险分=a.风险分, v1等级=a.等级, v2风险分=b.风险分, v2等级=b.等级,
                        旧标签=int(b.risk_label), 新标签=int(b.risk_label_v2), v1_Top3=a.Top3驱动, v2_Top3=b.Top3驱动))
    pd.DataFrame(cmp).to_csv(V2 / "表21_个案v1v2对比.csv", index=False, encoding="utf-8-sig")

    meta = dict(model="R3+R4：风险集 + 未见行业转人工复核", threshold=thr2, features=fs, dropped=t["dropped"], C=C,
                test=metrics(t["y"], t["p"], thr2), v1_threshold=thr1)
    json.dump(meta, open(V2 / "主模型摘要_v2.json", "w"), ensure_ascii=False, indent=1, default=float)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(lab).round(3).to_string())
    print(tab15.drop(columns=["说明"]).round(3).to_string())
    print(pd.DataFrame(ext).round(3).to_string())
    print(pd.DataFrame(grp).round(3).to_string())
    print(pd.DataFrame(fin).round(3).to_string())
    print(pd.DataFrame(resp).drop(columns=["说明"]).round(3).to_string())
    print(pd.DataFrame(lv).round(3).to_string())
    print(pd.DataFrame(cmp).to_string())
    print(shift.round(3).to_string())


if __name__ == "__main__":
    main()
