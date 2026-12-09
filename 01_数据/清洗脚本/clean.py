# -*- coding: utf-8 -*-
# 《人工智能工具应用实践》期末大作业 · 题目E 上市公司财务风险预警与可解释记分卡
# 作者：作者信息见提交材料
# 作用：原始数据 → 清洗后面板。只读原始文件，不改动原始文件；所有处理写入清洗日志。
# 运行：python 01_数据/清洗脚本/clean.py （或在根目录运行 python run_all.py）
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "01_数据" / "原始数据"
EXT = RAW / "第三步增量数据"
OUT = ROOT / "01_数据" / "清洗后数据"

# 增量数据里的行业写法与原表不一致：「房地产业」与原表「房地产」是同一行业（作者 核对后统一）
INDUSTRY_ALIAS = {"房地产业": "房地产"}


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig")  # 原始文件带 BOM


def clean(ci, fp, tag, log):
    """对一组 company_info + financial_panel 做清洗，返回合并后的面板。"""
    n0 = len(fp)
    # 1) 主键校验：公司表 company_id 唯一；面板 company_id+year 唯一
    log.append(dict(版本=tag, 步骤="主键校验", 对象="company_info",
                    结果=f"{len(ci)} 行，company_id 重复 {ci.company_id.duplicated().sum()} 个"))
    dup_key = fp.duplicated(["company_id", "year"]).sum()
    dup_row = fp.duplicated().sum()
    log.append(dict(版本=tag, 步骤="主键校验", 对象="financial_panel",
                    结果=f"{n0} 行，主键(company_id+year)重复 {dup_key} 行，整行重复 {dup_row} 行；"
                         f"公司 {fp.company_id.nunique()} 家，年度 {sorted(fp.year.unique().tolist())}"))
    assert dup_key == 0, "面板主键重复，需先确定保留规则"
    orphan = set(fp.company_id) - set(ci.company_id)
    assert not orphan, f"面板里有公司表没有的编号：{orphan}"

    # 2) 行业名称统一
    ci = ci.copy()
    for a, b in INDUSTRY_ALIAS.items():
        k = (ci.industry == a).sum()
        if k:
            ci.loc[ci.industry == a, "industry"] = b
            log.append(dict(版本=tag, 步骤="编码统一", 对象="industry",
                            结果=f"「{a}」→「{b}」{k} 家（同一行业两种写法）"))

    df = fp.merge(ci, on="company_id", how="left").sort_values(["company_id", "year"]).reset_index(drop=True)

    # 3) 缺失值：缺失不等于 0，能由报表勾稽关系精确还原的才还原，其余保留 NaN 交给建模阶段（只用训练期统计量）
    miss = df.isna().sum()
    log.append(dict(版本=tag, 步骤="缺失统计(处理前)", 对象="全部字段",
                    结果="；".join(f"{c} {int(v)}" for c, v in miss[miss > 0].items()) or "无缺失"))

    ident_ok = np.isclose(df.total_assets, df.total_liabilities + df.equity, rtol=1e-3)
    m = df.total_assets.isna()
    df["flag_total_assets_filled"] = m.astype(int)
    df.loc[m, "total_assets"] = df.loc[m, "total_liabilities"] + df.loc[m, "equity"]
    log.append(dict(版本=tag, 步骤="缺失处理", 对象="total_assets",
                    结果=f"{int(m.sum())} 行用 总负债+所有者权益 还原；非缺失行恒等式成立率 "
                         f"{ident_ok[~m].mean():.1%}（{int(ident_ok[~m].sum())}/{int((~m).sum())}）"))

    lag_rev = df.groupby("company_id").revenue.shift(1)
    both = df.revenue_prev.notna() & lag_rev.notna()
    agree = np.isclose(df.revenue_prev[both], lag_rev[both], rtol=1e-6)
    m = df.revenue_prev.isna() & lag_rev.notna()
    df["flag_revenue_prev_filled"] = m.astype(int)
    df.loc[m, "revenue_prev"] = lag_rev[m]
    left = int(df.revenue_prev.isna().sum())
    log.append(dict(版本=tag, 步骤="缺失处理", 对象="revenue_prev",
                    结果=f"{int(m.sum())} 行用本面板上一年 revenue 还原（两者同时存在的 {int(both.sum())} 行一致率 "
                         f"{agree.mean():.1%}）；仍缺 {left} 行（首年无上一年记录），保留 NaN"))
    lag_np = df.groupby("company_id").net_profit.shift(1)
    b2 = df.net_profit_prev.notna() & lag_np.notna()
    log.append(dict(版本=tag, 步骤="一致性核对", 对象="net_profit_prev",
                    结果=f"与本面板上一年 net_profit 一致率 {np.isclose(df.net_profit_prev[b2], lag_np[b2], rtol=1e-6).mean():.1%}"))

    for c in ["current_assets", "current_liabilities", "interest_expense"]:
        df[f"flag_{c}_missing"] = df[c].isna().astype(int)
        log.append(dict(版本=tag, 步骤="缺失处理", 对象=c,
                        结果=f"{int(df[c].isna().sum())} 行无法由勾稽关系还原，保留 NaN 并加缺失标记；"
                             f"相关比率在建模时用训练期中位数填补，不用 0"))

    # 4) 取值范围检查（只记录，不改值；异常值的缩尾在建模阶段按训练期分位数做）
    checks = {
        "audit_opinion∈{0,1}": df.audit_opinion.isin([0, 1]).all(),
        "risk_label∈{0,1}": df.risk_label.isin([0, 1]).all(),
        "pledge_ratio∈[0,1]": df.pledge_ratio.between(0, 1).all(),
        "total_assets>0": (df.total_assets > 0).all(),
        "revenue>0": (df.revenue > 0).all(),
        "equity>0": (df.equity > 0).all(),
    }
    log.append(dict(版本=tag, 步骤="取值范围检查", 对象="关键字段",
                    结果="；".join(f"{k} {'通过' if v else '不通过'}" for k, v in checks.items())))

    # 5) 标签：保留原口径；另按变更单 CR-E-01 生成新口径（连续两年被警示只计首次年度为 1）
    prev_lab = df.groupby("company_id").risk_label.shift(1)
    df["risk_label_v2"] = np.where((df.risk_label == 1) & (prev_lab == 1), 0, df.risk_label)
    log.append(dict(版本=tag, 步骤="标签新口径", 对象="risk_label_v2",
                    结果=f"连续被警示的第二年改为 0：受影响 {int((df.risk_label != df.risk_label_v2).sum())} 行；"
                         f"首年（2023）无法判断上一年是否被警示，按原值保留"))
    assert len(df) == n0
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = []
    ci, fp = read(RAW / "company_info.csv"), read(RAW / "financial_panel.csv")
    v1 = clean(ci, fp, "v1 原始80家", log)
    v1.to_csv(OUT / "panel_v1.csv", index=False, encoding="utf-8-sig")

    ci_e, fp_e = read(EXT / "company_info_ext.csv"), read(EXT / "financial_panel_ext.csv")
    assert not set(ci_e.company_id) & set(ci.company_id), "增量公司编号与原表重叠"
    v2 = clean(pd.concat([ci, ci_e]), pd.concat([fp, fp_e]), "v2 合并100家", log)
    old_ind = set(ci.industry)
    v2["is_new_company"] = v2.company_id.isin(ci_e.company_id).astype(int)
    v2["is_new_industry"] = (~v2.industry.isin(old_ind)).astype(int)
    new_inds = sorted(v2.loc[v2.is_new_industry == 1, "industry"].unique())
    log.append(dict(版本="v2 合并100家", 步骤="新行业识别", 对象="industry",
                    结果=f"原表未出现的行业：{new_inds}；涉及公司 "
                         f"{v2.loc[v2.is_new_industry == 1, 'company_id'].nunique()} 家"
                         f"（变更单只写了新能源 1 个新行业，数据里还有其他未见行业）"))
    v2.to_csv(OUT / "panel_v2.csv", index=False, encoding="utf-8-sig")

    lg = pd.DataFrame(log)
    lg.to_csv(OUT / "清洗日志.csv", index=False, encoding="utf-8-sig")
    print(lg.to_string())


if __name__ == "__main__":
    main()
