# -*- coding: utf-8 -*-
# 《人工智能工具应用实践》期末大作业 · 题目E · 导出记分卡页面数据
# 作者：作者信息见提交材料
# 只导出比率、分数、等级与驱动分解，不导出原始报表金额（课程数据不公开发布）。
import json
import numpy as np
import pandas as pd
from common import *

V1, V2 = OUT / "v1", OUT / "v2"
APP = ROOT / "03_应用"


def r6(x):
    return None if pd.isna(x) else round(float(x), 6)


def main():
    params = json.load(open(V2 / "主模型参数_v2.json", encoding="utf-8"))
    m1 = json.load(open(V1 / "主模型摘要_v1.json", encoding="utf-8"))
    m2 = json.load(open(V2 / "主模型摘要_v2.json", encoding="utf-8"))
    sc = pd.read_csv(V2 / "表19_记分卡结果_v2.csv", encoding="utf-8-sig")
    fe = pd.read_csv(V2 / "特征面板_v2.csv", encoding="utf-8-sig")
    raw = load("v2")
    prev = raw.groupby("company_id").risk_label.shift(1).fillna(0).astype(int)
    fs = [f["key"] for f in params["features"]]
    comps = []
    for cid, g in sc.groupby("company_id", sort=True):
        g = g.sort_values("year")
        first = g.iloc[0]
        years = []
        for i, r in g.iterrows():
            f = fe.loc[i]
            contrib = {k: round(float(r[f"分数贡献_{k}"]), 2) for k in fs}
            top = sorted(fs, key=lambda k: -float(r[f"分数贡献_{k}"]))[:3]   # 按全精度排序，避免四舍五入后并列换序
            top = [(k, contrib[k]) for k in top]
            years.append(dict(
                year=int(r.year), score=round(float(r.风险分), 1), level=int(r.等级),
                sample=r.样本, scope=r.适用范围, label_old=int(r.risk_label), label_new=int(r.risk_label_v2),
                prev_warned=int(prev.loc[i]),
                top3=[dict(key=k, name=FEAT_NAME[k], points=v, value=r6(f[k])) for k, v in top],
                contrib=contrib, base=round(float(r.基准分), 2),
                ratios={k: r6(f[k]) for k in FEAT_KEYS},
                aux=dict(audit_opinion=int(f.audit_opinion), pledge_ratio=r6(f.pledge_ratio))))
        comps.append(dict(id=cid, name=first.company_name, industry=first.industry,
                          is_new_company=int(first.is_new_company), is_new_industry=int(first.is_new_industry),
                          years=years))
    t1, t2 = m1["test"], m2["test"]
    data = dict(
        meta=dict(title="上市公司财务风险预警记分卡", version="v2（已响应变更单 CR-E-01）",
                  author="作者信息见提交材料", course="《人工智能工具应用实践》期末大作业 · 题目E",
                  model="逻辑回归记分卡（训练期 2023—2024 年，标签新口径：连续警示只计首次）",
                  disclaimer="仅用于课程分析，不构成投资建议。风险分是预警排序分，不是违约概率；数据为模拟脱敏数据，公司名称均为虚构。",
                  metrics=dict(v1=dict(AUC=t1["AUC"], Recall=t1["Recall"], Precision=t1["Precision"], F1=t1["F1"],
                                       threshold=m1["main_model"]["threshold"], note="v1：原80家，2025年测试期"),
                               v2=dict(AUC=t2["AUC"], Recall=t2["Recall"], Precision=t2["Precision"], F1=t2["F1"],
                                       threshold=m2["threshold"], note="v2：适用范围内，2025年测试期")),
                  feature_info={f[0]: dict(name=f[1], category=f[2], formula=f[3], direction=f[4]) for f in FEATURES}),
        model=params, companies=comps)
    APP.mkdir(exist_ok=True)
    json.dump(data, open(APP / "app_data.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))

    # 页面测试向量（不发布）：个案公司的原始报表输入与期望结果，用于核对页面计算器
    cases = pd.read_csv(V1 / "表11_个案解释.csv", encoding="utf-8-sig").公司.tolist()
    rawcols = ["revenue", "total_assets", "total_liabilities", "current_assets", "current_liabilities", "inventory",
               "receivables", "cash", "net_profit", "gross_profit", "operating_cash_flow", "interest_expense", "ebit",
               "equity", "revenue_prev", "net_profit_prev", "listing_year", "year", "industry"]
    tv = []
    for cid in cases:
        for i in raw.index[raw.company_id == cid]:
            tv.append(dict(input={c: (raw.loc[i, c] if isinstance(raw.loc[i, c], str) else r6(raw.loc[i, c])) for c in rawcols},
                           expect_ratios={k: r6(fe.loc[i, k]) for k in FEAT_KEYS},
                           expect_score=round(float(sc.loc[i, "风险分"]), 4), expect_level=int(sc.loc[i, "等级"])))
    json.dump(tv, open(V2 / "页面测试向量.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("companies", len(comps), "bytes", (APP / "app_data.json").stat().st_size, "test vectors", len(tv))


if __name__ == "__main__":
    main()
