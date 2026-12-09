// 《人工智能工具应用实践》期末大作业 · 题目E · 作者：作者信息见提交材料
// 页面逻辑：查询、结果卡、Top3 与分数分解、三年趋势（手写 SVG）、排名表、计算器、方法说明。
// 打分函数来自 scoring.js（构建时内联在本文件之前），数据来自内联的 #app-data。
// URL 参数：?id=E066&year=2025 直接打开某公司；?calc=example 填示例并计算；#rank 滚到排名表。

(function () {
  'use strict';

  const DATA = JSON.parse(document.getElementById('app-data').textContent);
  const META = DATA.meta, MODEL = DATA.model, COMPANIES = DATA.companies;
  const YEARS = [2023, 2024, 2025];
  const INFO = META.feature_info;
  const FEAT = {};
  MODEL.features.forEach((f) => { FEAT[f.key] = f; });
  const LV = {};
  MODEL.levels.forEach((l) => { LV[l.level] = l; });
  const BY_ID = {};
  COMPANIES.forEach((c) => { BY_ID[c.id] = c; });
  const INDUSTRIES = Array.from(new Set(COMPANIES.map((c) => c.industry)));
  const UNSEEN_INDUSTRIES = new Set(COMPANIES.filter((c) => c.is_new_industry).map((c) => c.industry));

  const state = { id: null, year: 2025 };

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (ch) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));

  // ---------- 格式化 ----------
  const MINUS = '−';
  function fixed(v, d) {
    const t = v.toFixed(d);
    return Number(t) === 0 ? t.replace('-', '') : t.replace('-', MINUS);   // 避免出现「−0.0」
  }
  function signed(p, d) {
    const t = Math.abs(p).toFixed(d == null ? 2 : d);
    return (Number(t) === 0 ? '' : (p < 0 ? MINUS : '+')) + t;
  }
  const PCT_KEYS = new Set(['lev', 'roa', 'roe', 'npm', 'gpm', 'rev_g', 'ocf_ta', 'accrual', 'np_chg']);
  // 按特征含义格式化：比率类用百分比，其余用倍数；ln_ta 显示原值；age 显示「年」
  function fmtVal(key, v, d) {
    if (v === null || v === undefined || Number.isNaN(v)) return '—';
    if (key === 'loss') return v ? '是' : '否';
    if (PCT_KEYS.has(key)) return fixed(v * 100, d == null ? 1 : d) + '%';
    if (key === 'ln_ta') return fixed(v, 2);
    if (key === 'age') return +v.toFixed(1) + ' 年';
    return fixed(v, 2) + ' 倍';
  }
  const fname = (key) => (INFO[key] && INFO[key].name) || (FEAT[key] && FEAT[key].name) || key;
  const isMissing = (v) => v === null || v === undefined || Number.isNaN(v);

  // ---------- 通用片段 ----------
  function levelBadge(n) {
    return `<span class="lvbadge lv${n}">第 ${n} 级 · ${esc(LV[n].name)}</span>`;
  }

  // 0–100 横条：五个等级色带 + 分界刻度 + 50 分预警线 + 当前分数标记
  function scoreBarHTML(score) {
    const segs = MODEL.levels.map((l) =>
      `<i class="lv${l.level}" style="width:${Math.min(l.max, 100) - l.min}%"></i>`).join('');
    const ticks = [0, 30, 40, 50, 60, 100].map((t) =>
      `<span style="left:${t}%">${t}</span>`).join('');
    return `<div class="sbar" role="img" aria-label="风险分 ${score.toFixed(1)}，满分 100，50 分为预警线">
      <div class="sbar-top"><span style="left:50%">预警线 50</span></div>
      <div class="sbar-track">${segs}
        <span class="sbar-warnline" style="left:50%"></span>
        <span class="sbar-marker" style="left:${Math.min(Math.max(score, 0), 100)}%"></span>
      </div>
      <div class="sbar-ticks">${ticks}</div>
    </div>`;
  }

  // 风险分大数字 + 等级徽标 + 横条（公司结果和计算器共用）
  function scoreBlockHTML(score, levelNo, note) {
    const lv = LV[levelNo];
    return `<div class="score-row">
      <div class="score-main">
        <div class="score-num">${score.toFixed(1)}<small>分</small></div>
        <div class="score-cap">风险分（0–100，预警排序分）</div>
        ${note ? `<div class="score-cap">${esc(note)}</div>` : ''}
      </div>
      <div class="score-side">
        <p class="level-line">${levelBadge(lv.level)}<span>复核频率：${esc(lv.review)}</span></p>
        <p>建议动作：${esc(lv.action)}</p>
        ${scoreBarHTML(score)}
      </div>
    </div>`;
  }

  // 一条驱动因素的对比句：取值 vs 训练期中位数，以及对风险分的影响
  function compareText(it) {
    const f = FEAT[it.key];
    const effect = `${it.points >= 0 ? '推高' : '拉低'}风险分 ${Math.abs(it.points).toFixed(2)} 分`;
    if (isMissing(it.value)) {
      return `该项数据缺失，已按训练期中位数 ${fmtVal(it.key, f.med)} 处理；${effect}`;
    }
    const rel = it.value > f.med ? '高于' : (it.value < f.med ? '低于' : '等于');
    return `${rel}训练期中位数（${fmtVal(it.key, f.med)}）；${effect}`;
  }

  // Top3 驱动：横向条形 + 取值 + 贡献 + 对比句。items: [{key,name,points,value}]
  function driversHTML(items, maxAbs) {
    return `<ol class="drivers">${items.map((it) => {
      const w = maxAbs > 0 ? Math.max(2, Math.abs(it.points) / maxAbs * 100) : 0;
      const cls = it.points >= 0 ? 'pos' : 'neg';
      return `<li class="drv">
        <div class="drv-head">
          <span class="drv-name">${esc(it.name)}</span>
          <span class="drv-val">取值 ${fmtVal(it.key, it.value)}</span>
          <span class="drv-pts ${cls}">${signed(it.points)} 分</span>
        </div>
        <div class="drv-bar"><i class="${cls}" style="width:${w.toFixed(1)}%"></i></div>
        <div class="drv-note">${esc(compareText(it))}</div>
      </li>`;
    }).join('')}</ol>`;
  }

  // 全部分数分解：基准分 + 每项贡献 = 分数（截断到 0–100）
  function breakdownHTML(base, contrib, ratios, score, open) {
    const rows = MODEL.features
      .map((f) => ({ f, pts: contrib[f.key], val: ratios[f.key] }))
      .sort((a, b) => b.pts - a.pts);
    const maxAbs = Math.max(...rows.map((r) => Math.abs(r.pts)), 0.01);
    const total = base + rows.reduce((s, r) => s + r.pts, 0);
    const clipped = total < 0 || total > 100;
    const body = rows.map((r) => {
      const cls = r.pts >= 0 ? 'pos' : 'neg';
      const val = isMissing(r.val)
        ? '<span class="filled">已用中位数填补</span>' : fmtVal(r.f.key, r.val);
      return `<tr>
        <td class="wrap-ok">${esc(r.f.name)}</td>
        <td class="num">${val}</td>
        <td class="num">${fmtVal(r.f.key, r.f.med)}</td>
        <td class="num">${signed(r.pts)}</td>
        <td class="col-bar"><span class="mini"><i class="${cls}" style="width:${(Math.abs(r.pts) / maxAbs * 100).toFixed(1)}%"></i></span></td>
      </tr>`;
    }).join('');
    return `<details class="breakdown"${open ? ' open' : ''}>
      <summary>全部分数分解（${rows.length} 项）</summary>
      <div class="table-scroll"><table>
        <thead><tr><th>指标</th><th class="num">取值</th><th class="num">训练期中位数</th>
          <th class="num">贡献（分）</th><th class="col-bar">方向</th></tr></thead>
        <tbody>
          <tr class="base-row"><td colspan="3">基准分（所有指标恰为训练期均值时的分数）</td>
            <td class="num">${fixed(base, 2)}</td><td class="col-bar"></td></tr>
          ${body}
          <tr class="sum-row"><td colspan="3">基准分 + 各项贡献 =</td>
            <td class="num">${fixed(total, 2)}</td><td class="col-bar"></td></tr>
          <tr class="final-row"><td colspan="3">风险分${clipped ? '（合计超出 0–100，已截断）' : '（合计在 0–100 内，无需截断）'}</td>
            <td class="num">${score.toFixed(1)}</td><td class="col-bar"></td></tr>
        </tbody>
      </table></div>
      <p class="muted" style="margin-top:8px">每项贡献 = 10/ln2 × 系数 × 标准化取值，以训练期均值为参照（取值恰为均值时贡献为 0）。
      贡献为正表示推高风险分，为负表示拉低。各项只保留两位小数，合计与总分可能差 0.0x（四舍五入）。</p>
    </details>`;
  }

  // ---------- 顶部 ----------
  function renderHeader() {
    $('app-title').textContent = META.title;
    $('app-course').textContent = `${META.course} · ${META.author}`;
    $('app-chips').innerHTML =
      `<span class="chip">版本：${esc(META.version)}</span><span class="chip">${esc(META.model)}</span>`;
    $('app-disclaimer').textContent = '免责声明：' + META.disclaimer;
    $('app-footer').textContent = `${META.course} · ${META.author} · 单文件离线页面，数据与算法均内嵌`;
  }

  // ---------- 查询 ----------
  const SAMPLE_GLOSS = {
    '训练期': '该年数据参与了模型拟合，分数含样本内成分',
    '测试期': '该年数据未参与建模，是样本外检验',
    '适用范围外': '不适用首次预警，分数仅供参考',
  };
  const SAMPLE_CLS = { '训练期': 's-train', '测试期': 's-test', '适用范围外': 's-out' };

  function yearOf(c, year) { return c.years.find((y) => y.year === year); }

  // 模糊匹配：编号/名称/行业包含查询串；或名称里按顺序出现查询的每个字
  function isSubseq(q, s) {
    let i = 0;
    for (const ch of s) if (ch === q[i] && ++i === q.length) return true;
    return q.length === 0;
  }
  function matchCompanies(q) {
    q = q.trim().toLowerCase();
    if (!q) return [];
    const out = [];
    for (const c of COMPANIES) {
      const id = c.id.toLowerCase(), name = c.name.toLowerCase();
      let rank = -1;
      if (id === q) rank = 0;
      else if (id.startsWith(q) || name.startsWith(q)) rank = 1;
      else if ((id + ' ' + name + ' ' + c.industry).toLowerCase().includes(q)) rank = 2;
      else if (isSubseq(q, name)) rank = 3;
      if (rank >= 0) out.push({ rank, c });
    }
    out.sort((a, b) => a.rank - b.rank || (a.c.id < b.c.id ? -1 : 1));
    return out.slice(0, 8).map((x) => x.c);
  }

  let suggList = [], suggActive = -1;
  function hideSugg() {
    $('sugg').hidden = true;
    $('q').setAttribute('aria-expanded', 'false');
    suggActive = -1;
  }
  function renderSugg() {
    const ul = $('sugg');
    if (!suggList.length) { hideSugg(); return; }
    ul.innerHTML = suggList.map((c, i) =>
      `<li role="option" data-id="${c.id}" aria-selected="${i === suggActive}">
        <span class="sid">${c.id}</span><span>${esc(c.name)}</span><span class="sind">${esc(c.industry)}</span></li>`
    ).join('');
    ul.hidden = false;
    $('q').setAttribute('aria-expanded', 'true');
  }
  function initSearch() {
    const q = $('q');
    q.addEventListener('input', () => { suggList = matchCompanies(q.value); suggActive = -1; renderSugg(); });
    q.addEventListener('focus', () => { if (q.value.trim()) { suggList = matchCompanies(q.value); renderSugg(); } });
    q.addEventListener('blur', () => setTimeout(hideSugg, 150));
    q.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        if (!suggList.length) return;
        e.preventDefault();
        const n = suggList.length;
        if (e.key === 'ArrowDown') suggActive = (suggActive + 1) % n;
        else suggActive = suggActive < 0 ? n - 1 : (suggActive - 1 + n) % n;
        renderSugg();
      } else if (e.key === 'Enter') {
        e.preventDefault();
        const pick = suggList[suggActive >= 0 ? suggActive : 0] || matchCompanies(q.value)[0];
        if (pick) { selectCompany(pick.id, false); hideSugg(); q.blur(); }
      } else if (e.key === 'Escape') {
        hideSugg();
      }
    });
    // mousedown 而不是 click：避免输入框先失焦把列表收掉
    $('sugg').addEventListener('mousedown', (e) => {
      const li = e.target.closest('li[data-id]');
      if (li) { e.preventDefault(); selectCompany(li.dataset.id, false); hideSugg(); }
    });

    $('years').innerHTML = YEARS.map((y) => `<button type="button" data-year="${y}">${y}</button>`).join('');
    $('years').addEventListener('click', (e) => {
      const b = e.target.closest('button[data-year]');
      if (b) { state.year = +b.dataset.year; renderAll(); }
    });
    $('quick').addEventListener('click', (e) => {
      const b = e.target.closest('button[data-id]');
      if (b) selectCompany(b.dataset.id, false);
    });
  }

  function selectCompany(id, scrollUp) {
    if (!BY_ID[id]) return;
    state.id = id;
    $('q').value = `${id} ${BY_ID[id].name}`;
    renderAll();
    if (scrollUp) $('search').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  // ---------- 结果卡 ----------
  function auxHTML(aux) {
    const hints = [];
    if (aux && aux.audit_opinion === 1) {
      hints.push('<div class="note alert"><b>辅助复核提示：</b>审计意见为非标准意见：直接进入人工复核</div>');
    }
    if (aux && aux.pledge_ratio !== null && aux.pledge_ratio >= 0.5) {
      hints.push(`<div class="note warn"><b>辅助复核提示：</b>控股股东质押比例 ${+(aux.pledge_ratio * 100).toFixed(1)}%：建议人工关注</div>`);
    }
    const plain = [];
    if (aux) {
      plain.push(aux.audit_opinion === 1 ? '审计意见：非标准' : '审计意见：标准');
      if (aux.pledge_ratio !== null && aux.pledge_ratio !== undefined) {
        plain.push(`控股股东质押比例：${+(aux.pledge_ratio * 100).toFixed(1)}%`);
      }
    }
    return hints.join('') +
      `<p class="muted" style="margin-top:8px">${esc(plain.join('；'))}。这两项不进入模型，只作人工复核提示。</p>`;
  }

  function renderResult() {
    const c = state.id && BY_ID[state.id];
    const y = c && yearOf(c, state.year);
    $('result').hidden = !y;
    if (!y) return;

    // 分数四舍五入后恰好落在分界线上、却属于另一个等级时，给出未取整的分数
    let note = '';
    const shown = Number(y.score.toFixed(1));
    if (levelOf(shown, MODEL.levels) !== y.level) {
      const r = scoreFromRatios(y.ratios, MODEL, c.industry);
      note = `四舍五入显示为 ${shown.toFixed(1)}，未取整约 ${r.score.toFixed(2)}，所以是第 ${y.level} 级`;
    }
    const tags = [`<span class="tag">${c.id}</span>`, `<span class="tag">${esc(c.industry)}</span>`,
      `<span class="tag">${y.year} 年</span>`];
    if (c.is_new_company) tags.push('<span class="tag">新增样本公司</span>');
    if (c.is_new_industry) tags.push('<span class="tag">未见行业</span>');

    const lab = (v) => (v === 1 ? '被警示' : '未被警示');
    $('res-card').innerHTML = `
      <div class="res-head"><h2>${esc(c.name)}</h2><div class="tags">${tags.join('')}</div></div>
      ${scoreBlockHTML(y.score, y.level, note)}
      ${y.scope !== '适用' ? `<div class="note warn"><b>适用范围外：</b>${esc(y.scope)}</div>` : ''}
      <div class="facts">
        <dl><dt>样本标签</dt>
          <dd><span class="tag ${SAMPLE_CLS[y.sample] || ''}">${esc(y.sample)}</span> ${esc(SAMPLE_GLOSS[y.sample] || '')}</dd></dl>
        <dl><dt>实际标签</dt>
          <dd>新口径（连续警示只计首次）：<b>${lab(y.label_new)}</b><br>旧口径（变更前）：<b>${lab(y.label_old)}</b></dd></dl>
      </div>
      ${auxHTML(y.aux)}`;

    // Top3 + 全部分数分解（直接用 Python 算好的结果，页面与报告数字一致）
    const maxAbs = Math.max(...y.top3.map((t) => Math.abs(t.points)), 0.01);
    $('drivers-card').innerHTML = `<h2>Top3 驱动因素</h2>
      <p class="muted">按分数贡献由高到低排名前三项指标（正值推高风险分、负值缓释风险分）；条形长度表示贡献幅度。</p>
      ${driversHTML(y.top3, maxAbs)}
      ${breakdownHTML(y.base, y.contrib, y.ratios, y.score, false)}`;

    renderTrend();
  }

  // ---------- 趋势 ----------
  const TREND_KEYS = ['lev', 'cur', 'cash_cl', 'icr', 'rev_g', 'roa'];

  function trendSVG(c, W) {
    const H = 270, ml = 34, mr = 14, mt = 14, mb = 46;
    const pw = W - ml - mr, ph = H - mt - mb;
    const X = (i) => ml + pw * (i + 0.5) / YEARS.length;
    const Y = (v) => mt + ph * (1 - v / 100);
    let s = `<svg class="trend-svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img"
      aria-label="${esc(c.name)} 2023 至 2025 年风险分趋势">`;
    // 等级色带
    MODEL.levels.forEach((l) => {
      const y1 = Y(Math.min(l.max, 100)), y2 = Y(l.min);
      s += `<rect x="${ml}" y="${y1.toFixed(1)}" width="${pw}" height="${(y2 - y1).toFixed(1)}"
        style="fill:var(--lv${l.level});fill-opacity:var(--band-opacity)"/>`;
    });
    // 纵轴刻度
    [0, 30, 40, 50, 60, 100].forEach((t) => {
      s += `<text class="t-muted" x="${ml - 6}" y="${(Y(t) + 4).toFixed(1)}" text-anchor="end" font-size="11">${t}</text>`;
    });
    // 50 分预警线
    s += `<line x1="${ml}" x2="${W - mr}" y1="${Y(50).toFixed(1)}" y2="${Y(50).toFixed(1)}"
      style="stroke:var(--text);stroke-width:1.5;stroke-dasharray:6 4"/>
      <text class="t-halo" x="${ml + 6}" y="${(Y(50) - 5).toFixed(1)}" font-size="11">预警线 50</text>`;
    // 折线与点
    const pts = YEARS.map((yr, i) => {
      const y = yearOf(c, yr);
      return y ? { yr, i, y, px: X(i), py: Y(y.score) } : null;
    }).filter(Boolean);
    if (pts.length > 1) {
      s += `<polyline points="${pts.map((p) => p.px.toFixed(1) + ',' + p.py.toFixed(1)).join(' ')}"
        style="fill:none;stroke:var(--muted);stroke-width:2"/>`;
    }
    pts.forEach((p) => {
      const out = p.y.sample === '适用范围外';
      s += out
        ? `<circle cx="${p.px.toFixed(1)}" cy="${p.py.toFixed(1)}" r="7" style="fill:var(--surface);stroke:var(--lv${p.y.level});stroke-width:4"/>`
        : `<circle cx="${p.px.toFixed(1)}" cy="${p.py.toFixed(1)}" r="7" style="fill:var(--lv${p.y.level});stroke:var(--text);stroke-width:1.5"/>`;
      const ly = p.py - 13 < mt + 6 ? p.py + 24 : p.py - 13;
      s += `<text class="t-halo" x="${p.px.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="middle" font-size="14">${p.y.score.toFixed(1)}</text>`;
    });
    // 横轴：年份 + 样本标签
    YEARS.forEach((yr, i) => {
      const y = yearOf(c, yr);
      const on = yr === state.year;
      s += `<text x="${X(i).toFixed(1)}" y="${H - mb + 18}" text-anchor="middle" font-size="13"
        ${on ? 'font-weight="700"' : ''}>${yr}${on ? '（当前）' : ''}</text>`;
      if (y) s += `<text class="t-muted" x="${X(i).toFixed(1)}" y="${H - mb + 34}" text-anchor="middle" font-size="11">${esc(y.sample)}</text>`;
    });
    return s + '</svg>';
  }

  function renderTrend() {
    const c = state.id && BY_ID[state.id];
    if (!c) return;
    const W = Math.max($('trend-chart').clientWidth || 640, 260);
    $('trend-chart').innerHTML = trendSVG(c, W);
    $('trend-legend').innerHTML = MODEL.levels.map((l) =>
      `<span><i class="lv${l.level}"></i>${esc(l.name)} ${l.min}–${l.max}</span>`).join('') +
      '<span><i class="hollow"></i>空心点：适用范围外，分数仅供参考</span>';

    const head = YEARS.map((yr) => `<th class="num">${yr}</th>`).join('');
    const rows = TREND_KEYS.map((k) => `<tr><td>${esc(fname(k))}</td>${YEARS.map((yr) => {
      const y = yearOf(c, yr);
      return `<td class="num">${y ? fmtVal(k, y.ratios[k]) : '—'}</td>`;
    }).join('')}</tr>`).join('');
    $('trend-table').innerHTML =
      `<table><thead><tr><th>关键比率</th>${head}</tr></thead><tbody>${rows}</tbody></table>`;
  }

  // ---------- 排名表 ----------
  function scopeShort(scope) {
    if (scope === '适用') return '适用';
    if (scope.indexOf('上年') >= 0) return '范围外 · 上年已警示';
    if (scope.indexOf('未见行业') >= 0) return '范围外 · 未见行业';
    return '范围外';
  }

  function initRankFilters() {
    const count = {};
    COMPANIES.forEach((c) => { count[c.industry] = (count[c.industry] || 0) + 1; });
    const inds = INDUSTRIES.slice().sort((a, b) => count[b] - count[a] || (a < b ? -1 : 1));
    $('f-industry').innerHTML = '<option value="">全部行业</option>' +
      inds.map((i) => `<option value="${esc(i)}">${esc(i)}（${count[i]}）</option>`).join('');
    $('f-level').innerHTML = '<option value="">全部等级</option>' +
      MODEL.levels.map((l) => `<option value="${l.level}">第 ${l.level} 级 · ${esc(l.name)}</option>`).join('');
    ['f-industry', 'f-level', 'f-scope'].forEach((id) => $(id).addEventListener('change', renderRank));
    $('rank-body').addEventListener('click', (e) => {
      const tr = e.target.closest('tr[data-id]');
      if (tr) selectCompany(tr.dataset.id, true);
    });
    $('rank-body').addEventListener('keydown', (e) => {
      if (e.key !== 'Enter') return;
      const tr = e.target.closest('tr[data-id]');
      if (tr) selectCompany(tr.dataset.id, true);
    });
  }

  function renderRank() {
    $('rank-year').textContent = state.year;
    const ind = $('f-industry').value, lvl = $('f-level').value, onlyScope = $('f-scope').checked;
    const rows = [];
    COMPANIES.forEach((c) => {
      const y = yearOf(c, state.year);
      if (!y) return;
      if (ind && c.industry !== ind) return;
      if (lvl && String(y.level) !== lvl) return;
      if (onlyScope && y.scope !== '适用') return;
      rows.push({ c, y });
    });
    rows.sort((a, b) => b.y.score - a.y.score || (a.c.id < b.c.id ? -1 : 1));
    $('rank-count').textContent = `共 ${rows.length} 家`;
    $('rank-body').innerHTML = rows.map((r, i) => {
      const t = r.y.top3[0];
      return `<tr data-id="${r.c.id}" tabindex="0" class="${r.c.id === state.id ? 'sel' : ''}">
        <td class="num">${i + 1}</td><td>${r.c.id}</td><td>${esc(r.c.name)}</td><td>${esc(r.c.industry)}</td>
        <td class="num"><b>${r.y.score.toFixed(1)}</b></td>
        <td>${levelBadge(r.y.level)}</td>
        <td title="${esc(r.y.scope)}">${esc(scopeShort(r.y.scope))}</td>
        <td>${t ? esc(t.name) + ' ' + signed(t.points) : '—'}</td></tr>`;
    }).join('') || '<tr><td colspan="8" class="muted">没有符合筛选条件的公司。</td></tr>';
  }

  // ---------- 统一刷新 ----------
  function renderYears() {
    $('years').querySelectorAll('button').forEach((b) => {
      b.setAttribute('aria-pressed', String(+b.dataset.year === state.year));
    });
  }
  function renderEmpty() {
    $('empty').hidden = !!state.id;
    if (state.id) return;
    const top = COMPANIES
      .map((c) => ({ c, y: yearOf(c, state.year) }))
      .filter((x) => x.y && x.y.scope === '适用')
      .sort((a, b) => b.y.score - a.y.score).slice(0, 5);
    $('quick').innerHTML = '<span class="muted">本年风险分最高的 5 家（适用范围内）：</span>' + top.map((x) =>
      `<button type="button" data-id="${x.c.id}">${x.c.id} ${esc(x.c.name)} · ${x.y.score.toFixed(1)}</button>`).join('');
  }
  function renderAll() {
    renderYears();
    renderEmpty();
    renderResult();
    renderRank();
  }

  // ---------- 计算器 ----------
  const CALC_GROUPS = [
    { title: '资产负债表（元）', money: true, items: [
      ['total_assets', '总资产'], ['total_liabilities', '总负债'], ['equity', '所有者权益'],
      ['current_assets', '流动资产'], ['current_liabilities', '流动负债'], ['inventory', '存货'],
      ['receivables', '应收账款'], ['cash', '货币资金'] ] },
    { title: '利润表（元）', money: true, items: [
      ['revenue', '营业收入'], ['gross_profit', '毛利（营业收入减营业成本）'], ['net_profit', '净利润'],
      ['ebit', '息税前利润（EBIT）'], ['interest_expense', '利息费用'] ] },
    { title: '现金流量表（元）', money: true, items: [
      ['operating_cash_flow', '经营活动现金流量净额'] ] },
    { title: '上年数据（元）', money: true, items: [
      ['revenue_prev', '上年营业收入'], ['net_profit_prev', '上年净利润'] ] },
    { title: '其他', money: false, items: [
      ['listing_year', '上市年份（如 2015）'], ['year', '评估年度（如 2025）'] ] },
  ];
  const CALC_LABEL = {};
  CALC_GROUPS.forEach((g) => g.items.forEach(([k, n]) => { CALC_LABEL[k] = n; }));
  CALC_LABEL.industry = '所属行业';

  // 示例：虚构的整齐数字（营业收入 10 亿元级别）
  const EXAMPLE = {
    revenue: 1000000000, total_assets: 2000000000, total_liabilities: 1000000000,
    current_assets: 800000000, current_liabilities: 500000000, inventory: 200000000,
    receivables: 250000000, cash: 150000000, net_profit: 60000000, gross_profit: 250000000,
    operating_cash_flow: 80000000, interest_expense: 40000000, ebit: 100000000,
    equity: 1000000000, revenue_prev: 900000000, net_profit_prev: 50000000,
    listing_year: 2015, year: 2025, industry: '制造业',
  };

  function buildCalcForm() {
    const inds = INDUSTRIES.concat(['其他']);
    $('calc-form').innerHTML = CALC_GROUPS.map((g) => {
      const fields = g.items.map(([k, n]) => `<label class="fld">
        <span>${esc(n)}${g.money ? '<em>（元）</em>' : ''}</span>
        <input type="text" inputmode="decimal" id="in_${k}" data-key="${k}" data-money="${g.money ? 1 : 0}"
          placeholder="留空则用中位数填补" autocomplete="off">
        <small class="muted" id="hint_${k}"></small></label>`).join('');
      const industry = g.title === '其他' ? `<label class="fld"><span>${CALC_LABEL.industry}</span>
        <select id="in_industry">${inds.map((i) => `<option value="${esc(i)}">${esc(i)}${UNSEEN_INDUSTRIES.has(i) ? '（未见行业）' : ''}</option>`).join('')}</select>
        <small class="muted">新能源、建筑业及「其他」均属未见行业，将提示转人工复核</small></label>
        <label class="fld"><span>上一年监管状态</span>
        <select id="in_prev_warned">
          <option value="unknown">未确认（手工试算）</option>
          <option value="0">上一年未被风险警示（风险集内）</option>
          <option value="1">上一年已被风险警示（适用范围外）</option>
        </select>
        <small class="muted">v2 仅对上一年未被警示的已有行业公司作首次预警</small></label>` : '';
      return `<div class="calc-group"><h3>${g.title}</h3><div class="calc-grid">${fields}${industry}</div></div>`;
    }).join('');
    // 金额旁边实时显示「约多少亿元/万元」，防止把万元当元填
    $('calc-form').addEventListener('input', (e) => {
      const el = e.target;
      if (!el.dataset || el.dataset.money !== '1') return;
      const v = toNum(el.value);
      const a = Math.abs(v);
      $('hint_' + el.dataset.key).textContent = Number.isNaN(v) ? '' :
        (a >= 1e8 ? `≈ ${fixed(v / 1e8, 2)} 亿元` : (a >= 1e4 ? `≈ ${fixed(v / 1e4, 2)} 万元` : ''));
    });
  }

  function fillExample() {
    Object.keys(EXAMPLE).forEach((k) => {
      const el = $('in_' + k);
      if (el) el.value = EXAMPLE[k];
    });
    document.querySelectorAll('#calc-form input[data-money="1"]').forEach((el) => {
      el.dispatchEvent(new Event('input', { bubbles: true }));
    });
    $('example-note').hidden = false;
  }

  function clearCalc() {
    document.querySelectorAll('#calc-form input').forEach((el) => { el.value = ''; el.removeAttribute('aria-invalid'); });
    document.querySelectorAll('#calc-form small[id^="hint_"]').forEach((el) => { el.textContent = ''; });
    $('calc-out').innerHTML = '';
    $('example-note').hidden = true;
  }

  function readCalcInput() {
    const input = {}, errors = [];
    document.querySelectorAll('#calc-form input[data-key]').forEach((el) => {
      el.removeAttribute('aria-invalid');
      const raw = el.value.replace(/[,，\s]/g, '');
      if (raw === '') { input[el.dataset.key] = null; return; }
      const v = Number(raw);
      if (!Number.isFinite(v)) {
        errors.push(CALC_LABEL[el.dataset.key]);
        el.setAttribute('aria-invalid', 'true');
      } else {
        input[el.dataset.key] = v;
      }
    });
    input.industry = $('in_industry').value;
    input.prev_warned = $('in_prev_warned') ? $('in_prev_warned').value : 'unknown';
    return { input, errors };
  }

  const CHECK_KEYS = ['lev', 'cur', 'roa', 'npm', 'ato', 'rec_turn'];

  function runCalc() {
    const { input, errors } = readCalcInput();
    const out = $('calc-out');
    if (errors.length) {
      out.innerHTML = `<div class="note alert"><b>输入有误：</b>${errors.map(esc).join('、')} 不是数字（只收阿拉伯数字，金额单位为元）。</div>`;
      return;
    }
    const res = scoreFromInput(input, MODEL);
    if (res.filled.length === MODEL.features.length) {   // 全空：算出来的只是「典型公司」，不给分数
      out.innerHTML = '<div class="note warn"><b>没有可计算的输入：</b>所有指标都留空，只会得到训练期中位数对应的分数，没有意义。请至少填写几项报表数字，或点「填入示例」。</div>';
      return;
    }
    const notes = [];
    if (res.assetsDerived) {
      notes.push('<div class="note info">总资产留空，已按「总负债 + 所有者权益」推算。</div>');
    }
    if (res.filled.length) {
      notes.push(`<div class="note warn"><b>已用中位数填补：</b>${res.filled.map((k) => esc(fname(k))).join('、')}（共 ${res.filled.length} 项，因输入留空或无法计算）。${
        res.filled.length * 2 >= MODEL.features.length ? '超过一半的指标被填补，这个分数几乎没有参考意义。' : ''}</div>`);
    }
    const isUnseen = input.industry === '其他' || UNSEEN_INDUSTRIES.has(input.industry);
    const isPrevWarned = input.prev_warned === '1';
    const isPrevUnknown = input.prev_warned === 'unknown';
    if (isUnseen && isPrevWarned) {
      notes.push(`<div class="note warn"><b>适用范围外（未见行业优先，且上年已警示）：</b>「${esc(input.industry)}」不在训练覆盖行业内，转人工复核；同时该企业上一年已处于警示状态，按监管状态管理、不做首次预警。以下分数仅供财务监测参考。</div>`);
    } else if (isUnseen) {
      notes.push(`<div class="note warn"><b>适用范围外（未见行业）：</b>「${esc(input.industry)}」不在训练覆盖行业内，自动转人工复核，以下分数仅供财务监测参考。</div>`);
    } else if (isPrevWarned) {
      notes.push('<div class="note warn"><b>适用范围外（上年已警示）：</b>该企业上一年已处于风险警示状态，按监管状态管理、不做首次预警，以下分数仅供财务监测参考。</div>');
    } else if (isPrevUnknown) {
      notes.push('<div class="note info"><b>试算范围提示：</b>当前未确认上一年监管状态；若该企业上一年已被风险警示，则属于 v2 适用范围外，须按监管状态管理，不作首次预警依据。</div>');
    }

    const checkRows = CHECK_KEYS.map((k) => `<tr>
      <td>${esc(fname(k))}</td><td class="wrap-ok">${esc(INFO[k].formula)}</td>
      <td class="num">${fmtVal(k, res.ratios[k], 2)}</td></tr>`).join('');

    const items = topDrivers(res.contrib, MODEL.features, 3).map((t) => (
      { key: t.key, name: t.name, points: t.points, value: res.ratios[t.key] }));
    const maxAbs = Math.max(...MODEL.features.map((f) => Math.abs(res.contrib[f.key])), 0.01);

    out.innerHTML = `${notes.join('')}
      <h3>手算核对指标</h3>
      <div class="table-scroll"><table class="check-table">
        <thead><tr><th>指标</th><th>公式</th><th class="num">结果</th></tr></thead>
        <tbody>${checkRows}</tbody></table></div>
      <h3>风险分</h3>
      ${scoreBlockHTML(res.score, res.level, '')}
      <h3>Top3 驱动因素</h3>
      ${driversHTML(items, maxAbs)}
      ${breakdownHTML(res.base, res.contrib, res.ratios, res.score, true)}`;
  }

  function initCalc() {
    buildCalcForm();
    $('btn-calc').addEventListener('click', runCalc);
    $('btn-example').addEventListener('click', () => { fillExample(); runCalc(); });
    $('btn-clear').addEventListener('click', clearCalc);
  }

  // ---------- 方法说明 ----------
  function renderMethod() {
    const k = MODEL.pdo / Math.LN2;
    const m = META.metrics;
    const n3 = (v) => (typeof v === 'number' ? v.toFixed(3) : '—');
    const nTrain = COMPANIES.reduce((s, c) => s + c.years.filter((y) => y.sample === '训练期').length, 0);
    const nTest = COMPANIES.reduce((s, c) => s + c.years.filter((y) => y.sample === '测试期').length, 0);
    const nOut = COMPANIES.reduce((s, c) => s + c.years.filter((y) => y.sample === '适用范围外').length, 0);

    const levelRows = MODEL.levels.map((l, i) => {
      const last = i === MODEL.levels.length - 1;
      const range = last ? `分数 ≥ ${l.min}` : `${l.min} ≤ 分数 < ${l.max}`;
      return `<tr><td>${levelBadge(l.level)}</td><td>${range}</td><td class="wrap-ok">${esc(l.action)}</td><td>${esc(l.review)}</td></tr>`;
    }).join('');

    const metricRows = [
      ['AUC（区分能力，越接近 1 越好）', 'AUC'],
      ['Recall（召回率：被警示的公司里抓出了多少）', 'Recall'],
      ['Precision（精确率：发出的预警里有多少是真的）', 'Precision'],
      ['F1（召回率与精确率的调和平均）', 'F1'],
      ['代价最优阈值（模型输出值，对应 50 分）', 'threshold'],
    ].map(([n, key]) => `<tr><td class="wrap-ok">${n}</td><td class="num">${n3(m.v1[key])}</td><td class="num">${n3(m.v2[key])}</td></tr>`).join('');

    const featRows = MODEL.features.map((f) => `<tr>
      <td>${esc(f.name)}</td><td>${esc(f.category)}</td><td class="wrap-ok">${esc(f.formula)}</td>
      <td class="num">${fmtVal(f.key, f.med)}</td><td class="num">${f.mu.toFixed(3)}</td><td class="num">${f.sd.toFixed(3)}</td>
      <td class="num">${fixed(f.lo, 3)} ~ ${fixed(f.hi, 3)}</td><td class="num">${f.coef >= 0 ? '+' : MINUS}${Math.abs(f.coef).toFixed(3)}</td></tr>`).join('');

    $('method-body').innerHTML = `
      <h3>1. 分数怎么来的</h3>
      <div class="formula">
        <div>① 缺失的比率用训练期中位数填补，再截尾到 [下界, 上界]；</div>
        <div>② 标准化：z = (x − 训练期均值) ÷ 训练期标准差；</div>
        <div>③ logit（对数几率）= 截距 ${fixed(MODEL.intercept, 3)} + Σ 系数 × z；</div>
        <div>④ <b>风险分 = 50 + ${k.toFixed(2)} × (logit − (${fixed(MODEL.logit_threshold, 3)}))</b>，再截断到 0–100；</div>
        <div>⑤ 每项指标的贡献 = ${k.toFixed(2)} × 系数 × z；基准分 = 50 + ${k.toFixed(2)} × (截距 − (${fixed(MODEL.logit_threshold, 3)})) = ${fixed(baseScore(MODEL), 2)}；基准分 + 各项贡献 = 未截断的风险分。</div>
      </div>
      <ul>
        <li><b>50 分</b>对应验证校准后的代价阈值（模型输出值 ${MODEL.threshold}）：达到或超过 50 分的公司触发预警。</li>
        <li>未截断线性刻度上，<b>每 +${MODEL.pdo} 分对应原始模型输出几率（odds）翻倍</b>；系数 ${k.toFixed(2)} = ${MODEL.pdo} ÷ ln 2。</li>
        <li>风险分是预警排序分，用来给公司排先后，不是某种概率的读数。${MODEL.industry_adj ? '本版本已按行业中位数对指标做行业调整。' : '本版本没有做行业调整。'}</li>
        <li>贡献以训练期均值为参照，所以取值接近中位数、但偏离均值的指标也可能有正负贡献。</li>
      </ul>
      <div class="table-scroll"><table>
        <thead><tr><th>模型使用的指标</th><th>类别</th><th>公式</th><th class="num">训练期中位数</th><th class="num">均值</th>
          <th class="num">标准差</th><th class="num">截尾区间</th><th class="num">系数</th></tr></thead>
        <tbody>${featRows}</tbody></table></div>

      <h3>2. 风险等级映射</h3>
      <div class="table-scroll"><table>
        <thead><tr><th>等级</th><th>分数区间</th><th>建议动作</th><th>复核频率</th></tr></thead>
        <tbody>${levelRows}</tbody></table></div>

      <h3>3. 模型指标（2025 年测试期）</h3>
      <div class="table-scroll"><table>
        <thead><tr><th>指标</th><th class="num">v1</th><th class="num">v2（当前）</th></tr></thead>
        <tbody>${metricRows}</tbody></table></div>
      <ul>
        <li>${esc(m.v1.note)}</li>
        <li>${esc(m.v2.note)}</li>
        <li>v1 与 v2 的样本范围和标签口径不同，两列数字不宜直接比较高低。</li>
      </ul>

      <h3>4. 适用范围规则</h3>
      <ul>
        <li><b>上一年已被警示的公司：</b>不做首次预警，按监管状态管理；页面仍显示分数，但标为「适用范围外」。</li>
        <li><b>训练样本里没出现过的行业：</b>转人工复核，分数仅供参考。</li>
        <li>数据共 ${COMPANIES.length} 家公司、${nTrain + nTest + nOut} 条公司年度记录：训练期 ${nTrain} 条，测试期 ${nTest} 条，适用范围外 ${nOut} 条。</li>
        <li>审计意见、控股股东质押比例不进入模型，只在结果卡里作为人工复核提示。</li>
      </ul>

      <h3>5. 局限与免责声明</h3>
      <ul>
        <li>${esc(META.disclaimer)}</li>
        <li>模型是只用 ${MODEL.features.length} 个财务比率的逻辑回归，没有行业景气、监管事件、舆情等信息；测试期适用范围内样本只有 ${nTest} 条，指标的波动会比较大。</li>
        <li>训练期的分数含样本内成分，看模型的真实表现应以测试期为准。</li>
        <li>计算器只做公式试算，不会保存或上传你输入的任何数字。</li>
      </ul>`;
  }

  // ---------- 启动 ----------
  function init() {
    renderHeader();
    initSearch();
    initRankFilters();
    initCalc();
    renderMethod();

    const qs = new URLSearchParams(location.search);
    const yr = +qs.get('year');
    if (YEARS.indexOf(yr) >= 0) state.year = yr;
    const id = (qs.get('id') || '').toUpperCase();
    if (BY_ID[id]) state.id = id;
    if (state.id) $('q').value = `${state.id} ${BY_ID[state.id].name}`;
    renderAll();

    if (qs.get('calc') === 'example') { fillExample(); runCalc(); }

    // 内容是脚本生成的，浏览器自带的锚点滚动可能早于内容；加载完成后手动滚一次
    window.addEventListener('load', () => {
      const target = qs.get('calc') === 'example' ? 'calc' : location.hash.slice(1);
      const el = target && document.getElementById(target);
      if (el) el.scrollIntoView();
    });
    // 图表按容器实际宽度绘制：容器宽度变了（旋转手机、拉伸窗口）就重画
    let timer = null;
    const redraw = () => { clearTimeout(timer); timer = setTimeout(renderTrend, 100); };
    if (window.ResizeObserver) new ResizeObserver(redraw).observe($('trend-chart'));
    else window.addEventListener('resize', redraw);
  }

  init();
})();
