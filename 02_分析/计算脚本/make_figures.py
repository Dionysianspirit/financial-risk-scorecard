# -*- coding: utf-8 -*-
# 《人工智能工具应用实践》期末大作业 · 题目E · 图表生成
# 作者：作者信息见提交材料
# 所有图只读 02_分析/中间结果 里的表，图中数字都能回到对应表格的行。200 dpi，宽 ≥ 1600 px。
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.metrics import roc_curve, precision_recall_curve
from common import *

V1, V2 = OUT / "v1", OUT / "v2"
# 字体：微软雅黑（中文、数字、负号统一，不用衬线字体）
for _f in ["msyh.ttc", "msyhbd.ttc"]:   # 微软雅黑是 .ttc 字体集，matplotlib 需手动登记（换机器时改成本机路径或换 Noto Sans CJK SC）
    _p = Path("/usr/share/fonts/truetype/ms-chinese") / _f
    if _p.exists():
        font_manager.fontManager.addfont(str(_p))
plt.rcParams["font.family"] = ["Microsoft YaHei", "Noto Sans CJK SC", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10.5
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"          # 分类色，固定顺序
LEVEL_C = ["#2F6DB5", "#5AA3D6", "#E3B23C", "#E07B39", "#B23A48"]  # 5 个等级（与页面一致，不含绿色）
DPI = 200


def rd(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def style(ax, xlabel=None, ylabel=None):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=9.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2)


def save(fig, name, title, note):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13.5, fontweight="bold", color=INK, y=0.995)
    import textwrap
    width = int(fig.get_figwidth() * 8.6)   # 每行大约能放的汉字数
    fig.text(0.01, -0.01, "\n".join(textwrap.wrap(note, width)), ha="left", va="top", fontsize=8.5, color=INK2)
    fig.savefig(FIG / name, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def pct(ax, axis="y"):
    f = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def fig1():
    d = rd(V1 / "特征面板_v1.csv")
    order = d.groupby("industry").lev.median().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    rng = np.random.default_rng(SEED)
    for i, ind in enumerate(order):
        g = d[d.industry == ind]
        ax.boxplot(g.lev, positions=[i], widths=0.55, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="#f2f2f2", color="#9e9e9e"), medianprops=dict(color=INK, lw=1.6),
                   whiskerprops=dict(color="#9e9e9e"), capprops=dict(color="#9e9e9e"))
        for lab, c, mk in [(0, BLUE, "o"), (1, ORANGE, "^")]:
            s = g[g.risk_label == lab]
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(s)), s.lev, s=22, color=c, marker=mk,
                       edgecolor="white", lw=0.6, zorder=3, label=("未被警示" if lab == 0 else "次年被警示") if i == 0 else None)
    ax.set_xticks(range(len(order)), [f"{o}\n(n={d[d.industry == o].company_id.nunique()}家)" for o in order])
    style(ax, ylabel="资产负债率（总负债/总资产）")
    pct(ax)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    save(fig, "图1_行业资产负债率分布.png", "图1  各行业资产负债率分布（原80家 × 2023—2025年，共240条）",
         "口径：表3_行业差异.csv、特征面板_v1.csv；箱体为四分位区间，横线为中位数。各行业中位数在48%—55%之间，差异小于行业内差异；每行业仅5—16家，行业统计量估计噪声大。")


def fig2():
    cc = rd(V1 / "表6_阈值代价曲线_验证期.csv")
    ct = rd(V1 / "表6b_阈值代价曲线_测试期_仅展示.csv")
    cm = rd(V1 / "表7_混淆矩阵.csv")
    thr = cm.loc[cm.阈值口径.str.contains("主口径"), "阈值"].iloc[0]
    raw = cm.loc[cm.阈值口径.str.contains("初版"), "阈值"].iloc[0]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(cc.阈值, cc.代价, color=BLUE, lw=2, label="验证期（2024年，用于推导阈值）")
    ax.plot(ct.阈值, ct.代价, color=ORANGE, lw=2, ls="--", label="测试期（2025年，仅展示，未参与选择）")
    ymax = max(cc.代价.max(), ct.代价.max())
    for x, txt, c in [(THEORY_THR, "理论阈值 1/6", INK2), (thr, f"主口径 {thr:.2f}\n(验证期校准后取1/6)", INK),
                      (raw, f"验证期代价最低点 {raw:.2f}\n(悬崖边，弃用)", INK2), (0.5, "默认 0.5", INK2)]:
        ax.axvline(x, color=c, lw=1, ls=":" if c == INK2 else "-")
        ax.text(x + 0.006, ymax * (0.97 if x != raw else 0.80), txt, fontsize=8.5, color=c, va="top")
    for df, c in [(cc, BLUE), (ct, ORANGE)]:
        y = np.interp(thr, df.阈值, df.代价)
        ax.scatter([thr], [y], s=40, color=c, edgecolor="white", zorder=4)
        ax.annotate(f"{y:.0f}", (thr, y), xytext=(-14, 6), textcoords="offset points", fontsize=9, color=INK)
    style(ax, "分类阈值（模型输出 ≥ 阈值即预警）", "误判总代价 = 5×漏判数 + 1×误判数")
    ax.set_xlim(0, 0.8)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "图2_阈值-代价曲线.png", "图2  阈值—代价曲线（逻辑回归主模型，漏判:误判 = 5:1）",
         "口径：表6、表6b、表7。验证期样本80条（正类21），测试期80条（正类21）。阈值只用验证期推导；样本量小，曲线呈阶梯状。")


def fig3():
    pr = rd(V1 / "预测明细_v1.csv")
    t = pr[(pr.折 == "折2（测试）") & (pr.行业标准化 == "否")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for (nm, g), c in zip(t.groupby("模型", sort=False), [BLUE, ORANGE]):
        f, tp, _ = roc_curve(g.y, g.p)
        axes[0].plot(f, tp, color=c, lw=2, label=f"{nm}  AUC={roc_auc_score(g.y, g.p):.3f}")
        p_, r_, _ = precision_recall_curve(g.y, g.p)
        axes[1].plot(r_, p_, color=c, lw=2, label=f"{nm}  PR-AUC={average_precision_score(g.y, g.p):.3f}")
    axes[0].plot([0, 1], [0, 1], color="#bdbdbd", lw=1, ls="--")
    base = t.groupby("模型").y.mean().iloc[0]
    axes[1].axhline(base, color="#bdbdbd", lw=1, ls="--")
    axes[1].text(0.02, base + 0.02, f"随机水平 {base:.1%}", fontsize=8.5, color=INK2)
    style(axes[0], "假正率 FPR（误判/全部未警示）", "真正率 TPR = Recall")
    style(axes[1], "召回率 Recall", "精确率 Precision")
    for ax in axes:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        pct(ax, "x"); pct(ax, "y")
        ax.legend(frameon=False, loc="lower right" if ax is axes[0] else "lower left", fontsize=9)
    axes[0].set_title("ROC 曲线", color=INK, fontsize=11)
    axes[1].set_title("PR 曲线", color=INK, fontsize=11)
    save(fig, "图3_ROC与PR曲线.png", "图3  测试期 ROC 与 PR 曲线（训练 2023—2024 → 测试 2025，原80家）",
         "口径：预测明细_v1.csv（折2测试期，不含行业标准化），与表5一致。测试期仅80条、正类21条，曲线波动较大。")


def fig4():
    g = rd(V1 / "表10_全局驱动因素.csv")
    g = g[g.主模型 == "入选"].head(5).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    cols = [ORANGE if v > 0 else BLUE for v in g.每1个标准差对应分数]
    ax.barh(g.中文名, g.每1个标准差对应分数, color=cols, height=0.55)
    for i, (v, r) in enumerate(zip(g.每1个标准差对应分数, g.随机森林排名)):
        ax.text(v + (0.3 if v > 0 else -0.3), i, f"{v:+.1f} 分   (随机森林第{r}位)", va="center",
                ha="left" if v > 0 else "right", fontsize=9, color=INK)
    ax.axvline(0, color="#9e9e9e", lw=1)
    style(ax, "该指标每高出 1 个标准差，风险分的变化（分）")
    ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
    lim = np.abs(g.每1个标准差对应分数).max() * 1.9
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-0.6, 5.0)
    ax.text(lim * 0.98, 4.6, "■ 橙色：该指标越高越危险", color=ORANGE, ha="right", fontsize=9)
    ax.text(-lim * 0.98, 4.6, "■ 蓝色：该指标越高越安全", color=BLUE, ha="left", fontsize=9)
    save(fig, "图4_Top5驱动因素.png", "图4  全局 Top5 驱动因素（逻辑回归标准化系数换算为分数）",
         f"口径：表10_全局驱动因素.csv，主模型训练期 2023—2024；括号内为随机森林测试期置换重要性排名，"
         f"逻辑回归前五中有 {(g.随机森林排名 <= 5).sum()} 项也在随机森林前五。系数反映相关，不代表因果。")


def fig5():
    cm = rd(V1 / "表7_混淆矩阵.csv")
    cm = cm[cm.折 == "折2（测试）"]
    pick = [("主口径", "代价阈值"), ("理论阈值", "理论阈值 1/6"), ("默认0.5", "默认 0.5")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), gridspec_kw=dict(wspace=0.12))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#257de0"])
    for ax, (key, nm) in zip(axes, pick):
        r = cm[cm.阈值口径.str.contains(key)].iloc[0]
        m = np.array([[r.TN, r.FP], [r.FN, r.TP]])
        ax.imshow(m, cmap=cmap, vmin=0, vmax=60)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{m[i, j]}", ha="center", va="center", fontsize=15, color=INK, fontweight="bold")
        ax.set_xticks([0, 1], ["预测：不预警", "预测：预警"])
        ax.set_yticks([0, 1], ["实际：未警示", "实际：被警示"] if ax is axes[0] else ["", ""])
        ax.tick_params(length=0, colors=INK2, labelsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{nm}（{r.阈值:.3f}）\nRecall {r.Recall:.1%}  Precision {r.Precision:.1%}  代价 {r.代价:.0f}",
                     fontsize=9.5, color=INK)
    save(fig, "图5_混淆矩阵.png", "图5  测试期混淆矩阵：三种阈值对比（2025年，80家，正类21）",
         "口径：表7_混淆矩阵.csv。代价 = 5×漏判 + 1×误判。默认0.5阈值漏判13家，代价是主口径的2.4倍；准确率不能作为唯一指标。")


def fig6():
    ab = rd(V1 / "表8_行业标准化对照.csv")
    ab = ab[ab.折 == "折2（测试）"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, met, target in [(axes[0], "AUC", 0.75), (axes[1], "Recall", 0.70)]:
        x = np.arange(2)
        for k, (std, c) in enumerate([("否", BLUE), ("是", ORANGE)]):
            vals = [ab[(ab.模型 == m) & (ab.行业标准化 == std)][met].iloc[0] for m in ["逻辑回归", "随机森林"]]
            b = ax.bar(x + (k - 0.5) * 0.36, vals, width=0.34, color=c, label="不做行业标准化" if std == "否" else "行业中位数调整")
            for xi, v in zip(x + (k - 0.5) * 0.36, vals):
                ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=9, color=INK)
        ax.axhline(target, color=INK2, lw=1, ls="--", label=f"题目要求 ≥{target}")
        ax.set_xticks(x, ["逻辑回归", "随机森林"])
        ax.set_ylim(0.5, 1.0)
        style(ax, ylabel=met)
        ax.set_title(met, fontsize=11, color=INK)
        ax.legend(frameon=False, loc="upper right", fontsize=9)
    g = lambda m, std, met: ab[(ab.模型 == m) & (ab.行业标准化 == std)][met].iloc[0]
    save(fig, "图6_行业标准化对照.png", "图6  行业标准化对照实验（测试期 2025，原80家）",
         f"口径：表8_行业标准化对照.csv；阈值各自按验证期推导。逻辑回归加行业调整后 AUC {g('逻辑回归','是','AUC') - g('逻辑回归','否','AUC'):+.3f}、"
         f"Recall {g('逻辑回归','是','Recall') - g('逻辑回归','否','Recall'):+.3f}；随机森林 AUC {g('随机森林','是','AUC') - g('随机森林','否','AUC'):+.3f}、"
         f"Recall {g('随机森林','是','Recall') - g('随机森林','否','Recall'):+.3f}。")


def fig7():
    sc = rd(V1 / "表13_记分卡结果_v1.csv")
    lv = rd(V1 / "表12_风险等级映射.csv")
    t = sc[sc.样本 == "测试期"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    for (lvl, name, lo, hi, *_), c in zip(LEVELS, LEVEL_C):
        ax.axvspan(lo, min(hi, 100), color=c, alpha=0.12, lw=0)
        ax.text((lo + min(hi, 100)) / 2, 1.04, f"{lvl}级", ha="center", fontsize=8.5, color=INK2,
                transform=ax.get_xaxis_transform())
    rng = np.random.default_rng(SEED)
    for lab, c, mk, y0 in [(0, BLUE, "o", 0.3), (1, ORANGE, "^", 0.7)]:
        s = t[t.risk_label == lab]
        ax.scatter(s.风险分, y0 + rng.uniform(-0.12, 0.12, len(s)), s=26, color=c, marker=mk, edgecolor="white", lw=0.6)
        ax.text(1, y0 + 0.17, f"{len(s)}家", fontsize=8.5, color=INK2)
    ax.axvline(50, color=INK, lw=1.2)
    ax.text(50.8, 0.95, "预警线 50 分", fontsize=8.5, color=INK, transform=ax.get_xaxis_transform())
    ax.set_xlim(0, 100); ax.set_ylim(0, 1)
    style(ax, "风险分（0—100，不是违约概率）")
    ax.grid(False)
    ax.set_yticks([0.3, 0.7], ["未被警示", "次年被警示"])
    ax.tick_params(axis="y", length=0)
    ax = axes[1]
    for k, (scope, c) in enumerate([("测试期2025", BLUE), ("全部三年", ORANGE)]):
        s = lv[lv.范围 == scope]
        xs = s.等级.values + (k - 0.5) * 0.36
        ax.bar(xs, s.实际警示率, width=0.34, color=c, label=scope)
        for x, v, n in zip(xs, s.实际警示率, s.公司年数):
            ax.text(x, v + 0.015, f"{v:.0%}\nn={n}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(1, 6), [f"{l}级\n{n}" for l, n, *_ in LEVELS], fontsize=8.5)
    ax.set_ylim(0, 1.08)
    pct(ax)
    style(ax, ylabel="该等级实际被警示比例")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    save(fig, "图7_风险分分布与等级检验.png", "图7  风险分分布与等级映射检验（逻辑回归主模型，原80家）",
         "口径：表13、表12。左图为测试期2025年80家；右图各等级实际警示率随等级单调上升，说明分数—等级映射有效。2023、2024年为训练期样本，警示率偏乐观。")


def fig8():
    cs = rd(V1 / "表11_个案解释.csv")
    sc = rd(V1 / "表13_记分卡结果_v1.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.2), sharex=True, gridspec_kw=dict(wspace=0.62))
    fig.subplots_adjust(top=0.80)
    for ax, (_, c) in zip(axes, cs.iterrows()):
        r = sc[(sc.company_id == c.公司) & (sc.year == 2025)].iloc[0]
        contrib = {FEAT_NAME[k.replace("分数贡献_", "")]: r[k] for k in sc.columns if k.startswith("分数贡献_")}
        top = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:6][::-1]
        names, vals = zip(*top)
        ax.barh(names, vals, color=[ORANGE if v > 0 else BLUE for v in vals], height=0.55)
        for i, v in enumerate(vals):
            ax.text(v + (0.4 if v > 0 else -0.4), i, f"{v:+.1f}", va="center", ha="left" if v > 0 else "right", fontsize=8.5)
        ax.axvline(0, color="#9e9e9e", lw=1)
        style(ax, "分数贡献（分）")
        ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=8.5)
        lab = "次年被警示" if c.实际标签 == 1 else "次年未被警示"
        ax.set_title(f"{c.个案} · {c.公司}（{c.行业}）\n{c.风险分:.1f}分 · {int(c.等级)}级 · 实际{lab}", fontsize=9.5, color=INK)
    axes[0].set_xlim(-24, 30)
    save(fig, "图8_个案分数分解.png", "图8  三家个案公司 2025 年风险分分解（基准分 + 各指标贡献 = 风险分）",
         f"口径：表11_个案解释.csv、表13（测试期，模型训练时未见其标签）。基准分 {cs.基准分.iloc[0]:.1f} 分；每家只画贡献绝对值最大的6项，其余见表13。")


def fig9():
    t = rd(V2 / "表15_变更前后性能对比.csv")
    r = rd(V2 / "表18_应对方案效果.csv")
    rows = pd.concat([t, r[r.场景.str.startswith("R4") | r.场景.str.startswith("R3+R4")]])
    labels = ["v1 基线\n80家·旧口径", "只加新公司\n100家·旧口径", "只改标签\n80家·新口径", "v2 直接重跑\n100家·新口径",
              "剔除新行业\n95家·新口径", "应对：风险集\n首次警示人群", "应对：风险集\n+新行业人工复核"]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    x = np.arange(len(rows))
    for k, (met, c) in enumerate([("测试期AUC", BLUE), ("测试期Recall", ORANGE), ("测试期Precision", AQUA)]):
        xs = x + (k - 1) * 0.26
        ax.bar(xs, rows[met], width=0.24, color=c, label=met.replace("测试期", ""))
        for xi, v in zip(xs, rows[met]):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.5, color=INK)
    ax.axhline(0.75, color=BLUE, lw=1, ls="--", label="AUC 要求 0.75")
    ax.axhline(0.70, color=ORANGE, lw=1, ls=":", label="Recall 要求 0.70")
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylim(0, 1.05)
    style(ax, ylabel="测试期指标（2025年）")
    ax.legend(frameon=False, ncol=5, loc="upper right", bbox_to_anchor=(1, 1.13), fontsize=9)
    save(fig, "图9_变更前后性能对比.png", "图9  变更单前后性能对比与应对方案（测试期 2025）",
         "口径：表15、表18。各场景沿用v1超参数，阈值均按验证期推导。标签改为“只计首次”是召回率下降的主因；按风险集划定适用范围后Recall恢复到0.84。")


def fig10():
    e = rd(V2 / "表16a_外推检验_v1模型打新公司.csv")
    e = e[e.标签口径 == "旧"]
    names = {"对照：原80家2025年测试期": "原80家\n2025测试期", "新公司全部三年(60行)": "新20家\n全部三年",
             "新公司中已有行业(45行)": "新公司\n已有行业", "新公司中未见行业(15行)": "新公司\n未见行业(新能源/建筑)"}
    e = e[e.子样本.isin(names)].set_index("子样本").loc[list(names)]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(len(e))
    for k, (met, c) in enumerate([("AUC", BLUE), ("Precision", AQUA), ("预警率", ORANGE)]):
        xs = x + (k - 1) * 0.26
        ax.bar(xs, e[met], width=0.24, color=c, label={"AUC": "AUC", "Precision": "Precision", "预警率": "被预警比例"}[met])
        for xi, v in zip(xs, e[met]):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=8, color=INK)
    ax.axhline(0.5, color="#9e9e9e", lw=1, ls="--", label="AUC=0.5 即随机水平")
    ax.set_xticks(x, [names[i] + f"\nn={int(e.loc[i, '样本数'])}" for i in e.index], fontsize=8.5)
    ax.set_ylim(0, 1.05)
    style(ax, ylabel="指标值（旧标签口径）")
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=9)
    save(fig, "图10_外推检验.png", "图10  外推检验：v1模型（只见过原80家）直接给新增20家打分",
         "口径：表16a、表16b。新公司资产负债率中位数61%（原样本52%），v1模型把一半新公司判为预警，AUC降到0.51，几乎失去区分能力。新公司仅60条、正类14条。")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for f in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10]:
        f()


if __name__ == "__main__":
    main()
