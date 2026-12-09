# -*- coding: utf-8 -*-
# 《人工智能工具应用实践》期末大作业 · 题目E · AI 纠错影响量化
# 作者：作者信息见提交材料
# 把 AI 初稿（06_过程/AI纠错证据/）里的方法性错误放回本项目的同一套数据与特征上复现，量化“错误做法 vs 修正后”的指标差。
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from common import *
from model_v1 import fit_predict, FOLDS

warnings.filterwarnings("ignore")
V = OUT / "v1"


def main():
    d = make_features(load("v1"))
    meta = json.load(open(V / "主模型摘要_v1.json", encoding="utf-8"))
    C, thr = meta["main_model"]["params"]["C"], meta["main_model"]["threshold"]
    rows = []

    # 错误1：一次随机切分（不分年度）代替滚动验证 —— 用到了“未来年度”的样本训练
    tr, te = train_test_split(d, test_size=0.3, stratify=d.risk_label, random_state=SEED)
    fs, _ = sign_select(tr, FEAT_KEYS, C, False)
    pp = Prep(fs).fit(tr)
    m = LogisticRegression(C=C, max_iter=5000).fit(pp.transform(tr), tr.risk_label)
    p = m.predict_proba(pp.transform(te))[:, 1]
    auc_rand = roc_auc_score(te.risk_label, p)
    share_future = (tr.year > te.year.min()).mean()
    _, _, b, p2, _, _ = fit_predict(d, FEAT_KEYS, "LR", {"C": C}, False, *FOLDS[1][1:])
    auc_wf = roc_auc_score(b.risk_label, p2)
    rows.append(dict(编号="E1", 错误="一次随机切分代替按时间滚动验证", 错误做法指标=f"随机切分测试AUC={auc_rand:.3f}",
                     修正后指标=f"滚动验证折2测试AUC={auc_wf:.3f}", 差异=f"{auc_rand - auc_wf:+.3f}",
                     说明=f"随机切分的训练集里有 {share_future:.0%} 的记录年份晚于部分测试记录；面板只有3年，按时间切更能代表“用今年报表预测明年”"))

    # 错误2：阈值用 0.5 或 Youden（隐含漏判=误判），而不是题设代价 5:1
    v = d[d.year == 2024]
    _, _, bv, pv, _, _ = fit_predict(d, FEAT_KEYS, "LR", {"C": C}, False, *FOLDS[0][1:])
    f, t_, th = roc_curve(bv.risk_label, pv)
    youden = float(th[np.argmax(t_ - f)])
    for nm, tt in [("默认0.5", 0.5), (f"Youden({youden:.3f})", youden)]:
        mw, mc = metrics(b.risk_label, p2, tt), metrics(b.risk_label, p2, thr)
        rows.append(dict(编号="E2", 错误=f"阈值用{nm}而非代价推导", 错误做法指标=f"Recall={mw['Recall']:.3f} 代价={mw['代价']}",
                         修正后指标=f"阈值{thr} Recall={mc['Recall']:.3f} 代价={mc['代价']}", 差异=f"代价{mw['代价'] - mc['代价']:+d}",
                         说明="代价=5×漏判+1×误判，测试期2025；Youden 在验证期2024上取"))

    # 错误3：把时点不明/与标签同时形成的字段放进模型（审计意见、质押比例；初稿还用了员工人数快照）
    s9 = pd.read_csv(V / "表9_敏感性分析_辅助字段.csv", encoding="utf-8-sig").set_index("特征集")
    rows.append(dict(编号="E3", 错误="使用审计意见、质押比例（及员工人数快照）作特征",
                     错误做法指标=f"测试AUC={s9.loc['+两者', '测试期AUC']:.3f}", 修正后指标=f"测试AUC={s9.loc['主特征', '测试期AUC']:.3f}",
                     差异=f"{s9.loc['+两者', '测试期AUC'] - s9.loc['主特征', '测试期AUC']:+.3f}",
                     说明="加回后AUC更高，但这部分提升来自与警示同时披露或取数时点不明的信息，不能算作提前预警能力（见泄漏排查表）"))

    # 错误4：只报 Accuracy —— 全判“不预警”也有 73.8%
    acc0 = 1 - d[d.year == 2025].risk_label.mean()
    m05, mc = metrics(b.risk_label, p2, 0.5), metrics(b.risk_label, p2, thr)
    rows.append(dict(编号="E4", 错误="只看准确率", 错误做法指标=f"全判不预警Accuracy={acc0:.3f}；0.5阈值Accuracy={m05['Accuracy']:.3f}",
                     修正后指标=f"主口径Accuracy={mc['Accuracy']:.3f}，Recall={mc['Recall']:.3f}",
                     差异=f"0.5阈值与主口径准确率差{m05['Accuracy'] - mc['Accuracy']:+.3f}，但Recall差{m05['Recall'] - mc['Recall']:+.3f}",
                     说明="正类只占26%，准确率掩盖漏判；同时报告Precision、Recall、F1、AUC"))

    # 错误5（本项目初版逻辑回归）：不加方向约束，部分系数方向与业务常识相反
    a = d[d.year.isin([2023, 2024])]
    pp0 = Prep(FEAT_KEYS).fit(a)
    m0 = LogisticRegression(C=C, max_iter=5000).fit(pp0.transform(a), a.risk_label)
    co = pd.Series(m0.coef_[0], index=FEAT_KEYS)
    wrong = [FEAT_NAME[k] for k, c in co.items() if (EXPECTED[k] == "+") != (c > 0)]
    p0 = m0.predict_proba(pp0.transform(b))[:, 1]
    rows.append(dict(编号="E5", 错误="逻辑回归系数方向与业务预期相反却直接用于解释",
                     错误做法指标=f"{len(wrong)}个特征方向相反：{'、'.join(wrong)}；测试AUC={roc_auc_score(b.risk_label, p0):.3f}",
                     修正后指标=f"方向约束逐步剔除后全部同向；测试AUC={auc_wf:.3f}", 差异=f"{auc_wf - roc_auc_score(b.risk_label, p0):+.3f}",
                     说明="例如“盈利（未亏损）”反而加分，个案解释讲不通；剔除只在训练期做"))

    # 错误6（本项目初版阈值规则）：验证期代价直接取最小，落在阶梯曲线的悬崖边
    cm = pd.read_csv(V / "表7_混淆矩阵.csv", encoding="utf-8-sig")
    cc = pd.read_csv(V / "表6_阈值代价曲线_验证期.csv", encoding="utf-8-sig").set_index("阈值")
    raw = cm[cm.阈值口径.str.contains("初版")]
    rv = raw[raw.折 == "折1（验证）"].iloc[0]
    rt = raw[raw.折 == "折2（测试）"].iloc[0]
    mn = cm[cm.阈值口径.str.contains("主口径") & (cm.折 == "折2（测试）")].iloc[0]
    nxt = round(rv.阈值 + 0.01, 2)
    rows.append(dict(编号="E6", 错误="阈值取验证期代价最小值（悬崖边）",
                     错误做法指标=f"阈值{rv.阈值:.2f}：验证期代价{int(rv.代价)}，但阈值{nxt}时代价跳到{int(cc.loc[nxt, '代价'])}；测试期Recall={rt.Recall:.3f} 代价={int(rt.代价)}",
                     修正后指标=f"验证期Platt校准后取1/6，阈值{mn.阈值:.3f}；测试期Recall={mn.Recall:.3f} 代价={int(mn.代价)}",
                     差异=f"测试期代价{int(rt.代价) - int(mn.代价):+d}",
                     说明="改动理由来自验证期曲线形状；测试期数字是事后对照，未用于选择。中途曾想用bootstrap平滑，核验发现代价是逐样本求和、重抽样平均与原曲线相同，放弃"))

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "06_过程" / "AI纠错_影响量化.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(out.drop(columns=["说明"]).to_string())


if __name__ == "__main__":
    main()
