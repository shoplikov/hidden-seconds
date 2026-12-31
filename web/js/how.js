// "How it works": the training trick (drawn live), pictures of each step, and the results chart.
import { $, $$, el, clamp, lerp, near, media } from './util.js';

// ---- the trick: a small drawn "modern video" with a boat, sampled at three moments
function scene(c, t, gap) {
  const x = c.getContext('2d'), w = c.width, h = c.height, u = w / 300, dx = (t - 1) * gap * u;
  x.globalCompositeOperation = 'source-over';
  x.fillStyle = '#bcd9ea'; x.fillRect(0, 0, w, h);
  x.fillStyle = '#fff'; for (const [a, b, r] of [[60, 42, 15], [80, 36, 20], [104, 43, 14]]) { x.beginPath(); x.arc(a * u + dx * .3, b * u, r * u, 0, 7); x.fill(); }
  x.fillStyle = '#5f8f58'; x.beginPath(); x.moveTo(0, 122 * u); x.quadraticCurveTo(70 * u, 78 * u, 150 * u, 118 * u); x.quadraticCurveTo(230 * u, 92 * u, 300 * u, 122 * u); x.lineTo(w, 130 * u); x.lineTo(0, 130 * u); x.fill();
  x.fillStyle = '#fff6e2'; x.fillRect(226 * u, 84 * u, 24 * u, 26 * u); x.fillStyle = '#a5452f'; x.beginPath(); x.moveTo(221 * u, 85 * u); x.lineTo(238 * u, 69 * u); x.lineTo(255 * u, 85 * u); x.fill();
  x.fillStyle = '#3f7892'; x.fillRect(0, 124 * u, w, h);
  x.fillStyle = 'rgba(255,255,255,.35)'; for (let i = 0; i < 9; i++) x.fillRect(((i * 71 + 20) % 280) * u, (140 + i * 11 % 60) * u, 26 * u, 1.6 * u);
  const bx = 135 * u + dx, by = 158 * u;
  x.fillStyle = '#fdfdfb'; x.beginPath(); x.moveTo(bx + 3 * u, by - 92 * u); x.lineTo(bx + 3 * u, by - 8 * u); x.lineTo(bx + 52 * u, by - 8 * u); x.fill();
  x.fillStyle = '#e8702a'; x.beginPath(); x.moveTo(bx - 3 * u, by - 78 * u); x.lineTo(bx - 3 * u, by - 8 * u); x.lineTo(bx - 34 * u, by - 8 * u); x.fill();
  x.fillStyle = '#3a2a24'; x.fillRect(bx - 1.5 * u, by - 96 * u, 3 * u, 96 * u);
  x.beginPath(); x.moveTo(bx - 46 * u, by - 3 * u); x.lineTo(bx + 60 * u, by - 3 * u); x.lineTo(bx + 42 * u, by + 17 * u); x.lineTo(bx - 32 * u, by + 17 * u); x.fill();
}
const only = (c, colour) => { const x = c.getContext('2d'); x.globalCompositeOperation = 'multiply'; x.fillStyle = colour; x.fillRect(0, 0, c.width, c.height); };
const LIGHT = ['#00f', '#0f0', '#f00'];

function trick(root) {
  const vid = $$('.vid', root), chan = $$('.chan', root), fake = $('.fake', root), input = $('input', root);
  for (const c of [...vid, ...chan, fake]) { const k = c === fake ? 2 : 1; c.width = 300 * k * 1.5; c.height = 210 * k * 1.5; }
  const draw = () => {
    const g = +input.value; input.style.setProperty('--v', g / +input.max);
    input.setAttribute('aria-valuetext', g < 4 ? 'No gap, no ghosts' : g < 20 ? 'Short gap, thin colour edges' : 'Long gap, clear ghosts');
    vid.forEach((c, i) => scene(c, i, g));
    chan.forEach((c, i) => { scene(c, i, g); only(c, LIGHT[i]); });
    const x = fake.getContext('2d'); x.globalCompositeOperation = 'source-over'; x.fillStyle = '#000'; x.fillRect(0, 0, fake.width, fake.height); x.globalCompositeOperation = 'lighter';
    chan.forEach(c => x.drawImage(c, 0, 0, fake.width, fake.height));
  };
  input.addEventListener('input', draw); draw();
}

// ---- pictures for the network steps, cut from a real plate
function steps(root, plates) {
  const p = plates.find(q => q.focus) || plates[0]; if (!p) return;
  if (p.preview) root.after(el('p', { className: 'sub standin' }, 'For now the pictures in steps two and three come from a simple stand-in, not from the trained network.'));
  const f = p.focus || { x: .3, y: .3, w: .4, h: .4 };
  // widen the focus box to the shape of the frame
  const ar = 1, W = p.w * f.w, H = p.h * f.h, w = Math.max(W, H * ar) / p.w, h = w * p.w / ar / p.h;
  const bx = clamp(f.x + f.w / 2 - w / 2, 0, 1 - w), by = clamp(f.y + f.h / 2 - h / 2, 0, 1 - h);
  near(root, () => $$('[data-file]', root).forEach(i => {
    const n = i.dataset.file === 'mid' ? 'f' + String((p.frames - 1) >> 1).padStart(2, '0') : i.dataset.file;
    i.style.backgroundImage = n === 'speed' ? `url(${media(p.id, n)}), linear-gradient(rgba(10,14,13,.6), rgba(10,14,13,.6)), url(${media(p.id, 'e1')})` : `url(${media(p.id, n)})`;
    i.style.backgroundSize = `${100 / w}% ${100 / h}%`;
    i.style.backgroundPosition = `${bx / (1 - w || 1) * 100}% ${by / (1 - h || 1) * 100}%`;
  }));
}

// ---- results
const NS = 'http://www.w3.org/2000/svg';
const s = (t, a = {}, text) => { const n = document.createElementNS(NS, t); for (const k in a) n.setAttribute(k, a[k]); if (text != null) n.textContent = text; return n; };
const num = v => Number.isFinite(v);
function ticks(lo, hi, want) {
  if (!(hi > lo)) { lo -= .5; hi += .5; }
  const raw = (hi - lo) / want, m = 10 ** Math.floor(Math.log10(raw)), st = [1, 2, 2.5, 5, 10].map(k => k * m).find(k => k >= raw);
  const a = []; for (let v = Math.floor(lo / st) * st; v < hi + st * .999; v += st) a.push(+v.toFixed(6)); return a;
}
const isOurs = (r, rows) => rows.some(q => q.kind) ? r === rows.find(q => q.kind === 'model') : /ours|main|tritime/i.test(r.name + r.label);

function results(root, data) {
  const rows = (data?.rows || []).filter(r => num(r.psnr));
  if (!rows.length) return;
  root.hidden = false;
  const ours = rows.find(r => isOurs(r, rows)), tip = $('.tip', root), dots = $('.dots', root), lines = $('.lines', root);
  const parts = [data.test_clips && `${data.test_clips.toLocaleString('en')} clips`, data.test_videos && `${data.test_videos.toLocaleString('en')} videos`].filter(Boolean);
  $('.tested', root).textContent = parts.length ? `Tested on ${parts.join(' from ')} that the network never saw in training. They are modern videos, so the true frames are known.` : '';
  const worn = r => r.degraded?.overall?.psnr;
  if (rows.some(r => num(worn(r)))) $('.tested', root).textContent += ' The charts show clean input, without the wear of old glass. The table also gives PSNR on input with simulated wear.';

  const metrics = [['psnr', 'PSNR, dB', 'higher is better', 1], ['ssim', 'SSIM', 'higher is better', 3], ['lpips', 'LPIPS', 'lower is better', 3]].filter(m => rows.every(r => num(r[m[0]])));
  const over = (g, html) => {
    const put = () => { tip.textContent = html; tip.hidden = false; const a = g.getBoundingClientRect(), b = root.getBoundingClientRect(); tip.style.transform = `translate(${clamp(a.left + a.width / 2 - b.left - tip.offsetWidth / 2, 0, b.width - tip.offsetWidth)}px, ${a.top - b.top - tip.offsetHeight - 8}px)`; };
    g.addEventListener('pointerenter', put); g.addEventListener('focus', put);
    for (const e of ['pointerleave', 'blur']) g.addEventListener(e, () => { tip.hidden = true; });
  };

  function drawDots() {
    dots.replaceChildren(...metrics.map(([k, name, note, dp]) => {
      const W = Math.max(240, dots.clientWidth > 760 ? (dots.clientWidth - 40 * (metrics.length - 1)) / metrics.length : dots.clientWidth), row = 46, top = 8, H = top + rows.length * row + 26;
      const ci = r => r.clean?.overall?.[k + '_ci'] || null, all = rows.flatMap(r => [r[k], ...(ci(r) || [])]);
      const tk = ticks(Math.min(...all), Math.max(...all), 3), lo = tk[0], hi = tk[tk.length - 1], X = v => 6 + (v - lo) / (hi - lo) * (W - 52);
      const g = s('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${name}, ${note}. ` + rows.map(r => `${r.label}: ${r[k].toFixed(dp)}`).join('. ') });
      tk.forEach(v => { g.append(s('line', { x1: X(v), x2: X(v), y1: top, y2: H - 22, class: 'grid' }), s('text', { x: X(v), y: H - 6, class: 'tick', 'text-anchor': X(v) < 14 ? 'start' : 'middle' }, String(v))); });
      rows.forEach((r, i) => {
        const y = top + i * row + 31, me = r === ours, c = ci(r), q = s('g', { class: me ? 'me' : '' });
        q.append(s('text', { x: 6, y: y - 12, class: 'name' }, r.label || r.name));
        if (c) q.append(s('line', { x1: X(c[0]), x2: X(c[1]), y1: y, y2: y, class: 'ci' }));
        q.append(s('circle', { cx: X(r[k]), cy: y, r: me ? 7 : 5, class: 'dot' }), s('text', { x: X(c ? c[1] : r[k]) + 11, y: y + 4.5, class: 'val' }, r[k].toFixed(dp)));
        const hitb = s('rect', { x: 0, y: y - 25, width: W, height: row, fill: 'transparent' }); q.append(hitb);
        over(hitb, `${r.label || r.name}: ${r[k].toFixed(dp)}${c ? `, 95% range ${c[0].toFixed(dp)} to ${c[1].toFixed(dp)}` : ''}`);
        g.append(q);
      });
      return el('figure', {}, el('figcaption', {}, el('b', {}, name), ' ' + note), g);
    }));
  }

  const by = (data.by_gap || []).filter(d => num(d.psnr) && rows.some(r => r.name === d.name)), gaps = [...new Set(by.map(d => d.gap))];
  function drawLines() {
    if (gaps.length < 2) { lines.hidden = true; return; }
    const box = $('.plot', lines), W = box.clientWidth, H = 330, pen = document.createElement('canvas').getContext('2d');
    pen.font = '700 15px Text, sans-serif';
    const need = Math.max(...rows.map(r => pen.measureText(r.label || r.name).width)) + 44, wide = W - need > 420, L = 38, R = wide ? need : 16, T = 12, B = 34;
    const tk = ticks(Math.min(...by.map(d => d.psnr)), Math.max(...by.map(d => d.psnr)), 4), lo = tk[0], hi = tk[tk.length - 1];
    const X = i => L + i / (gaps.length - 1) * (W - L - R), Y = v => T + (hi - v) / (hi - lo) * (H - T - B);
    const g = s('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'PSNR against the time between exposures, one line per method. Values are in the table below.' });
    tk.forEach(v => g.append(s('line', { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: 'grid' }), s('text', { x: L - 8, y: Y(v) + 4, class: 'tick', 'text-anchor': 'end' }, String(v))));
    gaps.forEach((v, i) => g.append(s('text', { x: X(i), y: H - 8, class: 'tick', 'text-anchor': i ? i === gaps.length - 1 && !wide ? 'end' : 'middle' : 'start' }, String(v))));
    const series = rows.map((r, n) => ({ r, n, pts: gaps.map((v, i) => { const d = by.find(q => q.name === r.name && q.gap === v); return d && [X(i), Y(d.psnr), d.psnr, v]; }).filter(Boolean) })).filter(q => q.pts.length);
    series.sort((a, b) => (a.r === ours) - (b.r === ours));
    const dash = ['', '7 5', '2 5', '10 4 2 4', '1 7'];
    let others = 0; const ends = [];
    series.forEach(q => {
      const me = q.r === ours, ds = me ? '' : dash[others++ % dash.length]; q.dash = ds;
      const k = s('g', { class: me ? 'me' : '' });
      k.append(s('polyline', { points: q.pts.map(p => p[0] + ',' + p[1]).join(' '), class: 'line', 'stroke-dasharray': ds }));
      q.pts.forEach(p => { const c = s('circle', { cx: p[0], cy: p[1], r: me ? 5.5 : 4, class: 'dot' }), hb = s('circle', { cx: p[0], cy: p[1], r: 16, fill: 'transparent' }); over(hb, `${q.r.label}, ${p[3]}: ${p[2].toFixed(1)} dB`); k.append(c, hb); });
      g.append(k); ends.push({ q, y: q.pts[q.pts.length - 1][1], x: q.pts[q.pts.length - 1][0] });
    });
    if (wide) {
      ends.sort((a, b) => a.y - b.y); let last = -99;
      ends.forEach(e => { e.ly = Math.max(e.y, last + 19); last = e.ly; });
      const spill = last - (H - B); if (spill > 0) ends.forEach(e => { e.ly -= spill; });
      ends.forEach(e => g.append(s('path', { d: `M${e.x + 8},${e.y} L${e.x + 20},${e.ly} H${e.x + 26}`, class: 'lead' }), s('text', { x: e.x + 32, y: e.ly + 4.5, class: 'name' + (e.q.r === ours ? ' strong' : '') }, e.q.r.label)));
    }
    const leg = el('ul', { className: 'legend' }); leg.hidden = wide;
    [...series].reverse().forEach(q => { const k = s('svg', { width: 30, height: 10 }); k.append(s('line', { x1: 0, x2: 30, y1: 5, y2: 5, class: 'line' + (q.r === ours ? ' me' : ''), 'stroke-dasharray': q.dash })); leg.append(el('li', {}, k, q.r.label)); });
    box.replaceChildren(g, leg);
  }

  // the same numbers as a table
  const table = $('table', root), damaged = rows.every(r => num(worn(r))), head = ['Method', ...metrics.map(m => m[1]), ...(damaged ? ['PSNR, worn input'] : []), ...gaps.map(g => `PSNR, gap ${g}`)];
  table.replaceChildren(el('thead', {}, el('tr', {}, ...head.map(h => el('th', { scope: 'col' }, h)))), el('tbody', {}, ...rows.map(r => el('tr', { className: r === ours ? 'me' : '' }, el('th', { scope: 'row' }, r.label || r.name), ...metrics.map(m => el('td', {}, r[m[0]].toFixed(m[3]))), damaged ? el('td', {}, worn(r).toFixed(1)) : null, ...gaps.map(g => el('td', {}, by.find(d => d.name === r.name && d.gap === g)?.psnr.toFixed(1) ?? ''))))));
  let w = 0; const again = () => { if (root.clientWidth !== w) { w = root.clientWidth; drawDots(); drawLines(); } };
  new ResizeObserver(again).observe(root); again();
}

export function how(root, plates, metrics) {
  trick($('.trick', root)); steps($('.steps5', root), plates); results($('#results', root), metrics);
}
