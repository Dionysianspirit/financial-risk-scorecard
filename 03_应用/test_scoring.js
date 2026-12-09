// 《人工智能工具应用实践》期末大作业 · 题目E · 作者：作者信息见提交材料
// 记分卡测试：node test_scoring.js [测试向量路径]
//   第 1 部分：app_data.json 里每个公司每一年，用 ratios 重算，与存的结果核对
//   第 2 部分：Python 导出的测试向量（原始报表 → 比率 → 分数），验证 JS 与 Python 一致
//   第 3 部分：行业中性化分支（当前模型未启用，用合成模型验证代码路径）
const fs = require('fs');
const path = require('path');
const S = require('./src/scoring.js');

const data = JSON.parse(fs.readFileSync(path.join(__dirname, 'app_data.json'), 'utf8'));
const model = data.model;
const vecPath = process.argv[2] ||
  path.join(__dirname, '..', '02_分析', '中间结果', 'v2', '页面测试向量.json');

let pass = 0, fail = 0;
const failures = [];
function check(ok, msg) {
  if (ok) pass++;
  else { fail++; failures.push(msg); }
}

// ---------- 第 1 部分：app_data.json 自洽 ----------
let n1 = 0;
const part1 = { score: [0, 0], level: [0, 0], contrib: [0, 0], sum: [0, 0], sumStored: [0, 0] };
function tally(key, ok, msg) {
  part1[key][ok ? 0 : 1]++;
  check(ok, msg);
}
for (const c of data.companies) {
  for (const y of c.years) {
    n1++;
    const tag = `${c.id} ${y.year}`;
    const r = S.scoreFromRatios(y.ratios, model, c.industry);
    tally('score', Math.abs(r.score - y.score) <= 0.05,
      `${tag} 分数 重算=${r.score.toFixed(4)} 存=${y.score}`);
    tally('level', r.level === y.level,
      `${tag} 等级 重算=${r.level}（未取整分 ${r.score.toFixed(4)}）存=${y.level}`);
    let ok = true, detail = '';
    for (const f of model.features) {
      const d = Math.abs(r.contrib[f.key] - y.contrib[f.key]);
      if (!(d <= 0.01)) { ok = false; detail += ` ${f.key}:重算${r.contrib[f.key].toFixed(4)}/存${y.contrib[f.key]}`; }
    }
    tally('contrib', ok, `${tag} 贡献不一致:${detail}`);
    // 基准分 + 各项贡献 = 未截断分数（重算值，应是浮点级别的一致）
    const sum = r.base + model.features.reduce((s, f) => s + r.contrib[f.key], 0);
    tally('sum', Math.abs(sum - r.rawScore) <= 1e-9,
      `${tag} 基准+贡献=${sum} 未截断分=${r.rawScore}`);
    // 存的基准分 + 存的贡献（各取两位小数，12 项最多累计约 0.06 的取整误差）
    const sumStored = y.base + model.features.reduce((s, f) => s + y.contrib[f.key], 0);
    const rawStoredOK = Math.abs(sumStored - Math.min(Math.max(sumStored, 0), 100)) < 1e-9
      ? Math.abs(sumStored - y.score) <= 0.1 : true;   // 被截断的分数不做此项比较
    tally('sumStored', rawStoredOK, `${tag} 存的基准+存的贡献=${sumStored.toFixed(3)} 存分=${y.score}`);
  }
}
console.log(`[1] app_data.json：${data.companies.length} 家公司 × 3 年 = ${n1} 条`);
for (const [k, label] of [['score', '分数（差≤0.05）'], ['level', '等级一致'],
  ['contrib', '每项贡献（差≤0.01）'], ['sum', '基准+贡献=未截断分（重算）'],
  ['sumStored', '存的基准+存的贡献≈存分（差≤0.1，取整误差）']]) {
  console.log(`    ${label}：通过 ${part1[k][0]}，失败 ${part1[k][1]}`);
}

// ---------- 第 2 部分：Python 测试向量 ----------
let n2 = 0, vecSkipped = false, strictRelMiss = 0;
if (!fs.existsSync(vecPath)) {
  vecSkipped = true;
  console.log(`[2] 跳过：未找到测试向量文件 ${vecPath}`);
} else {
  const vecs = JSON.parse(fs.readFileSync(vecPath, 'utf8'));
  vecs.forEach((v, i) => {
    n2++;
    const tag = `向量#${i + 1}(${v.input.industry} ${v.input.year})`;
    const ratios = S.computeRatios(v.input);
    for (const [k, exp] of Object.entries(v.expect_ratios)) {
      const got = ratios[k];
      let ok;
      if (exp === null) ok = Number.isNaN(got);
      else if (Number.isNaN(got)) ok = false;
      else {
        // 要求相对误差 ≤ 1e-6。但向量里的期望值只保留 6 位小数（如 0.03309 实为 0.0330897），
        // 对 |值|<0.5 的比率，相对 1e-6 在数学上做不到；所以同时接受「与 6 位小数的期望值
        // 差不超过半个末位（5e-7）」，即 JS 值四舍五入到 6 位后等于期望值。strictRel 单独计数、如实打印。
        const absd = Math.abs(got - exp);
        const strict = absd <= 1e-6 * Math.abs(exp);
        if (!strict) strictRelMiss++;
        ok = strict || absd <= 5e-7 + 1e-12;
      }
      check(ok, `${tag} 比率 ${k}：JS=${got} 期望=${exp}`);
    }
    const r = S.scoreFromInput(v.input, model);
    check(Math.abs(r.score - v.expect_score) <= 0.01,
      `${tag} 分数 JS=${r.score.toFixed(4)} 期望=${v.expect_score}`);
    check(r.level === v.expect_level, `${tag} 等级 JS=${r.level} 期望=${v.expect_level}`);
  });
  console.log(`[2] 测试向量：${n2} 条，每条含 20 个比率 + 分数 + 等级`);
  console.log(`    其中 ${strictRelMiss} 个比率按字面「相对误差≤1e-6」不满足，但都落在期望值 6 位小数的取整范围内（原因见代码注释）`);
}

// ---------- 第 3 部分：缺失值与行业中性化（合成模型，独立手算） ----------
{
  // 缺失输入：留空的字段 → NaN，并用中位数填补
  const empty = S.scoreFromInput({}, model);
  check(empty.filled.length === model.features.length, '全空输入应填补全部特征');
  check(Number.isFinite(empty.score), '全空输入仍应给出有限分数');
  // 除数为 0 → NaN
  const r0 = S.computeRatios({ revenue: 1, revenue_prev: 0, total_assets: 0, net_profit: 1 });
  check(Number.isNaN(r0.rev_g) && Number.isNaN(r0.roa) && Number.isNaN(r0.ln_ta), '除数为 0 应得 NaN');
  // 总资产缺失 → 总负债 + 所有者权益
  const r1 = S.computeRatiosDetail({ total_liabilities: 30, equity: 70 });
  check(r1.assetsDerived && Math.abs(r1.ratios.lev - 0.3) < 1e-12, '总资产缺失应按负债+权益推算');

  // 行业中性化：合成一个 2 特征模型，手算 logit
  const syn = {
    intercept: 0.1, logit_threshold: -1, pdo: 10, base: 50, industry_adj: true,
    features: [
      { key: 'lev', med: 0.5, lo: 0.1, hi: 0.9, mu: 0.0, sd: 0.2, coef: 1.0, binary: false },
      { key: 'loss', med: 0, lo: 0, hi: 1, mu: 0.3, sd: 0.5, coef: 0.5, binary: true },
    ],
    industry_median: { 甲: { lev: 0.6, loss: 0.2 } },
    global_median: { lev: 0.4, loss: 0.1 },
    levels: model.levels,
  };
  const K = 10 / Math.LN2;
  // 已知行业：lev 被截到 0.9，再减行业中位数 0.6 → 0.3；loss 是二值，不做行业调整
  let e = S.scoreFromRatios({ lev: 1.5, loss: 1 }, syn, '甲');
  let logit = 0.1 + 1.0 * ((0.9 - 0.6 - 0) / 0.2) + 0.5 * ((1 - 0.3) / 0.5);
  check(Math.abs(e.score - Math.min(Math.max(50 + K * (logit + 1), 0), 100)) < 1e-9, '行业中性化（已知行业）');
  // 未见行业：用全局中位数 0.4 → 0.9-0.4 = 0.5
  e = S.scoreFromRatios({ lev: 1.5, loss: 1 }, syn, '乙');
  logit = 0.1 + 1.0 * ((0.9 - 0.4) / 0.2) + 0.5 * ((1 - 0.3) / 0.5);
  check(Math.abs(e.score - Math.min(Math.max(50 + K * (logit + 1), 0), 100)) < 1e-9, '行业中性化（未见行业用全局中位数）');
  // 缺失 → 先用 med 填补，再减行业中位数
  e = S.scoreFromRatios({ lev: NaN, loss: NaN }, syn, '甲');
  logit = 0.1 + 1.0 * ((0.5 - 0.6) / 0.2) + 0.5 * ((0 - 0.3) / 0.5);
  check(Math.abs(e.score - Math.min(Math.max(50 + K * (logit + 1), 0), 100)) < 1e-9, '行业中性化（缺失先填 med）');
  console.log('[3] 缺失值、除零、总资产推算、行业中性化：已检查');
}

// ---------- 汇总 ----------
console.log('');
if (failures.length) {
  console.log('失败明细（最多显示 30 条）：');
  failures.slice(0, 30).forEach((m) => console.log('  - ' + m));
}
console.log(`通过 ${pass} 条，失败 ${fail} 条` + (vecSkipped ? '（测试向量部分已跳过）' : ''));
process.exit(fail === 0 ? 0 : 1);
