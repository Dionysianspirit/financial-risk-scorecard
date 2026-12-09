// 《人工智能工具应用实践》期末大作业 · 题目E · 作者：作者信息见提交材料
// 记分卡打分核心：纯函数，浏览器和 node 通用，不依赖 DOM。
// 算法必须与 Python 分析脚本完全一致：
//   原始报表 → 20 个比率 → 缺失用中位数填补 → 截尾 → 标准化 → 逻辑回归 → 风险分

// 把输入转成有限数字；空值、空串、非数字、Infinity 一律当缺失（NaN）
function toNum(v) {
  if (v === null || v === undefined) return NaN;
  if (typeof v === 'string') {
    if (v.trim() === '') return NaN;
    v = Number(v.replace(/,/g, ''));
  }
  return Number.isFinite(v) ? v : NaN;
}

// 安全除法：任一项缺失或除数为 0 → NaN；结果为 ±Infinity 也当 NaN
function div(a, b) {
  if (Number.isNaN(a) || Number.isNaN(b) || b === 0) return NaN;
  const r = a / b;
  return Number.isFinite(r) ? r : NaN;
}

function clamp(x, lo, hi) {
  return Math.min(Math.max(x, lo), hi);
}

// 由原始报表字段算 20 个比率。input 的字段名见 test 向量。
// 返回 { ratios, assetsDerived }：assetsDerived 表示总资产是按「总负债+所有者权益」推算的
function computeRatiosDetail(input) {
  const g = (k) => toNum(input[k]);
  const rev = g('revenue'), tl = g('total_liabilities'), ca = g('current_assets');
  const cl = g('current_liabilities'), inv = g('inventory'), rec = g('receivables');
  const cash = g('cash'), np = g('net_profit'), gp = g('gross_profit');
  const ocf = g('operating_cash_flow'), ie = g('interest_expense'), ebit = g('ebit');
  const eq = g('equity'), revPrev = g('revenue_prev'), npPrev = g('net_profit_prev');

  // 清洗规则：总资产缺失而总负债、所有者权益都有 → 总资产 = 总负债 + 所有者权益
  let ta = g('total_assets');
  let assetsDerived = false;
  if (Number.isNaN(ta) && !Number.isNaN(tl) && !Number.isNaN(eq)) {
    ta = tl + eq;
    assetsDerived = true;
  }

  const ratios = {
    lev: div(tl, ta),
    cur: div(ca, cl),
    quick: div(ca - inv, cl),
    cash_cl: div(cash, cl),
    icr: div(ebit, ie),
    roa: div(np, ta),
    roe: div(np, eq),
    npm: div(np, rev),
    gpm: div(gp, rev),
    loss: Number.isNaN(np) ? NaN : (np < 0 ? 1 : 0),
    ato: div(rev, ta),
    rec_turn: div(rev, rec),
    inv_turn: div(rev - gp, inv),
    ocf_ta: div(ocf, ta),
    ocf_cl: div(ocf, cl),
    accrual: div(np - ocf, ta),
    rev_g: div(rev, revPrev) - 1,
    np_chg: div(np - npPrev, ta),
    ln_ta: ta > 0 ? Math.log(ta) : NaN,
    age: g('year') - g('listing_year'),
  };
  for (const k of Object.keys(ratios)) {
    if (!Number.isFinite(ratios[k])) ratios[k] = NaN;
  }
  return { ratios, assetsDerived };
}

function computeRatios(input) {
  return computeRatiosDetail(input).ratios;
}

// 从 levels 里找 min ≤ score 的最大等级；返回等级编号（1–5）
function levelOf(score, levels) {
  let best = null;
  for (const lv of levels) {
    if (score >= lv.min && (best === null || lv.min > best.min)) best = lv;
  }
  return best ? best.level : null;
}

// 基准分：所有特征都取标准化后的 0（z=0）时的分数
function baseScore(model) {
  const k = model.pdo / Math.LN2;
  return model.base + k * (model.intercept - model.logit_threshold);
}

// 由比率打分。industry 只在 model.industry_adj 为 true 时使用。
// 返回：score（截断后）、rawScore（未截断）、level、base、contrib{key:分}、filled[被中位数填补的特征]、
//       z{key}、logit
function scoreFromRatios(ratios, model, industry) {
  const k = model.pdo / Math.LN2;
  let logit = model.intercept;
  const contrib = {}, z = {}, filled = [];

  for (const f of model.features) {
    let x = toNum(ratios[f.key]);
    if (Number.isNaN(x)) {            // 1. 缺失 → 训练期中位数
      x = f.med;
      filled.push(f.key);
    }
    x = clamp(x, f.lo, f.hi);         // 2. 截尾
    if (model.industry_adj && !f.binary) {   // 3. 行业中性化
      const im = model.industry_median && model.industry_median[industry];
      const m = im && im[f.key] !== undefined && im[f.key] !== null
        ? im[f.key] : model.global_median[f.key];
      x -= m;
    }
    const zj = (x - f.mu) / f.sd;     // 4. 标准化
    z[f.key] = zj;
    logit += f.coef * zj;
    contrib[f.key] = k * f.coef * zj;
  }

  const rawScore = model.base + k * (logit - model.logit_threshold);
  const score = clamp(rawScore, 0, 100);
  return {
    score, rawScore, logit, z, contrib, filled,
    base: baseScore(model),
    level: levelOf(score, model.levels),
  };
}

// 由原始报表直接打分（计算器用）
function scoreFromInput(input, model) {
  const { ratios, assetsDerived } = computeRatiosDetail(input);
  const res = scoreFromRatios(ratios, model, input.industry);
  res.ratios = ratios;
  res.assetsDerived = assetsDerived;
  return res;
}

// 分数贡献最大的前 n 项（按贡献从大到小）
function topDrivers(contrib, features, n) {
  const name = {};
  for (const f of features) name[f.key] = f.name;
  return Object.keys(contrib)
    .map((key) => ({ key, name: name[key], points: contrib[key] }))
    .sort((a, b) => b.points - a.points)
    .slice(0, n);
}

if (typeof module !== 'undefined') {
  module.exports = {
    toNum, div, clamp, computeRatios, computeRatiosDetail, levelOf, baseScore,
    scoreFromRatios, scoreFromInput, topDrivers,
  };
}
