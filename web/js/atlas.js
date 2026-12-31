// The archive as one picture. Every plate is three small rectangles of light (blue, green, red).
// Nothing moved: they overlap and look white. Something moved: they come apart.
import { $, el, LIGHT, calm, clamp, lerp, smooth, inOut, fit, loop, pad5, locScan, media } from './util.js';

const SURVEY_WIDTH = 396;                               // atlas speeds are pixels in scans about this wide

export function atlas(root, data, plates, open) {
  const cv = $('canvas.sky', root), x = cv.getContext('2d', { alpha: false }), info = $('.info', root), sorts = [...root.querySelectorAll('.sort button')], find = $('.find', root);
  const n = data.length, own = new Map(plates.map(p => [p.id, p]));
  const cells = data.map((d, i) => {
    const pct = d.speed / SURVEY_WIDTH * 100;
    return { ...d, i, pct, sx: 0, sy: 0, light: .2 + .8 * Math.sqrt(clamp(d.moving / .2)), gap: Math.sqrt(clamp(d.moving / .16)) * clamp(.35 + pct / 1.6), ph: (d.id * 2.399) % 6.283, own: own.has(d.id) };
  });
  const byMotion = [...cells].sort((a, b) => b.moving - a.moving).map(c => c.i), rank = [];
  byMotion.forEach((c, k) => { rank[c] = k; });
  const byId = new Map(cells.map(c => [c.id, c]));
  let sort = 'number', mixv = 0, goal = 0, sel = null, hover = null, cols = 0, cw = 0, ch = 0, T = 0, ptr = null, glow = 0, tick = 0;

  function layout(w) {
    const target = w < 600 ? 14.4 : w < 1000 ? 18 : 22;
    cols = Math.round(w / target); cw = w / cols; ch = cw / 1.12;
    const h = Math.ceil(n / cols) * ch;
    if (Math.abs(cv.clientHeight - h) > 1) cv.style.height = h + 'px';
  }
  const pos = (c, k) => {
    const a = c.i, b = rank[c.i], ax = a % cols, ay = Math.floor(a / cols), bx = b % cols, by = Math.floor(b / cols);
    return [lerp(ax, bx, k) * cw, lerp(ay, by, k) * ch];
  };
  function draw() {
    layout(cv.clientWidth);
    const [w, h, r] = fit(cv), k = inOut(mixv);
    x.setTransform(r, 0, 0, r, 0, 0); x.globalCompositeOperation = 'source-over'; x.fillStyle = '#0a0e0d'; x.fillRect(0, 0, w, h);
    x.globalCompositeOperation = 'lighter';
    const pw = cw * .56, ph = ch * .6, reach = cw * .42, R = cw * 5;
    for (const c of cells) { const q = pos(c, k); c.sx = q[0]; c.sy = q[1]; }
    // shift of each plate's colours, then one pass per colour: one fill style, brightness through alpha
    for (const c of cells) {
      c.d = c.gap < .02 ? 0 : c.gap * (.82 + .18 * Math.sin(T * 1.3 + c.ph));
      if (ptr && glow > 0) { const near = 1 - clamp(Math.hypot(c.sx + cw / 2 - ptr[0], c.sy + ch / 2 - ptr[1]) / R); if (near > 0) c.d *= 1 - glow * smooth(near); }
    }
    const ox = (cw - pw) / 2, oy = (ch - ph) / 2;
    for (let e = 0; e < 3; e++) {
      x.fillStyle = LIGHT[e];
      for (const c of cells) { const q = (e - 1) * c.d * reach; x.globalAlpha = c.light; x.fillRect(c.sx + ox + q, c.sy + oy + q * .3, pw, ph); }
    }
    x.globalAlpha = 1;
    x.globalCompositeOperation = 'source-over';
    x.lineWidth = Math.max(1, cw * .06); x.strokeStyle = '#fff';
    for (const c of cells) if (c.own) x.strokeRect(c.sx + 1, c.sy + 1, cw - 2, ch - 2);
    const s = hover || sel;
    if (s) { x.lineWidth = 3; x.strokeStyle = '#ffd23c'; x.strokeRect(s.sx - 2, s.sy - 2, cw + 4, ch + 4); }
  }
  const wake = loop(cv, dt => {
    if (!calm()) T += dt;
    const g = ptr ? 1 : 0; glow = calm() ? 0 : Math.abs(g - glow) < .01 ? g : lerp(glow, g, 1 - Math.exp(-dt * 8));
    if (mixv !== goal) mixv = calm() ? goal : goal > mixv ? Math.min(goal, mixv + dt / 1.1) : Math.max(goal, mixv - dt / 1.1);
    // the slow breathing needs only half the frames; anything the visitor does gets all of them
    if (mixv !== goal || ptr || !(tick++ % 2)) draw();
    return !calm() || mixv !== goal;
  }, '0px');

  function show(c, pinned) {
    if (!c) return;
    tick = 0;
    const p = own.get(c.id), pic = $('.pic', info);
    $('.no', info).textContent = '№ ' + pad5(c.id);
    $('.t', info).textContent = p ? p.title : c.moving > .1 ? 'A lot moved' : c.moving > .03 ? 'Some things moved' : c.moving > .005 ? 'A little moved' : 'Almost nothing moved';
    $('.m', info).textContent = c.moving > .0005 ? `${(c.moving * 100).toFixed(1)}% of the detail moved, typically by ${c.pct.toFixed(1)}% of the frame width per gap` : 'No clear motion found';
    pic.hidden = !p; if (p) pic.style.backgroundImage = `url(${media(c.id, 'sprite')})`, pic.style.backgroundSize = p.frames * 100 + '% 100%';
    const b = $('.act', info); b.replaceChildren(p
      ? el('button', { type: 'button', onclick: () => open(c.id, { scroll: true }) }, 'Open', el('span', { className: 'more' }, ' in the viewer'))
      : el('a', { href: locScan(c.id), target: '_blank', rel: 'noopener' }, 'See the scan', el('span', { className: 'vh' }, ` of plate ${c.id} at the Library of Congress, new tab`)));
    if (pinned) cv.setAttribute('aria-label', `Plate ${c.id}. ${$('.t', info).textContent}. ${$('.m', info).textContent}.`);
  }
  const hit = e => {
    const b = cv.getBoundingClientRect(), px = e.clientX - b.left, py = e.clientY - b.top;
    const k = Math.floor(py / ch) * cols + clamp(Math.floor(px / cw), 0, cols - 1);
    ptr = [px, py];
    return goal ? cells[byMotion[k]] : cells[k];
  };
  cv.addEventListener('pointermove', e => { if (e.pointerType !== 'mouse') return; const c = hit(e); if (c && c !== hover) { hover = c; show(c); cv.style.cursor = c.own ? 'pointer' : 'crosshair'; } wake(); });
  cv.addEventListener('pointerleave', () => { ptr = null; hover = null; tick = 0; if (sel) show(sel); wake(); });
  cv.addEventListener('click', e => { const c = hit(e); if (e.pointerType !== 'mouse') ptr = null; if (!c) return; sel = c; show(c, true); if (c.own && e.pointerType === 'mouse') open(c.id, { scroll: true }); wake(); });
  cv.addEventListener('keydown', e => {
    const d = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -cols, ArrowDown: cols }[e.key];
    if (d) {
      const seq = goal ? byMotion : null, at = sel ? (seq ? rank[sel.i] : sel.i) : 0, to = clamp(at + d, 0, n - 1);
      sel = cells[seq ? seq[to] : to]; show(sel, true);
      const y = cv.getBoundingClientRect().top + Math.floor(to / cols) * ch;
      if (y < 60 || y > innerHeight - 160) scrollBy({ top: y - innerHeight / 2, behavior: 'instant' });
    } else if (e.key === 'Enter' && sel) sel.own ? open(sel.id, { scroll: true }) : $('.act a', info)?.click();
    else return;
    e.preventDefault(); wake();
  });
  sorts.forEach(b => b.addEventListener('click', () => { sort = b.dataset.sort; goal = sort === 'motion' ? 1 : 0; tick = 0; sorts.forEach(q => q.setAttribute('aria-pressed', q === b)); wake(); }));
  find.addEventListener('submit', e => {
    e.preventDefault();
    const v = +find.elements.n.value, c = byId.get(v);
    if (c) { sel = c; show(c, true); $('.m', info).scrollIntoView({ block: 'nearest', behavior: 'instant' }); wake(); }
    else { $('.no', info).textContent = '№ ' + (v || ''); $('.t', info).textContent = 'No scan with this number'; $('.m', info).textContent = ''; $('.act', info).replaceChildren(); $('.pic', info).hidden = true; }
  });
  addEventListener('resize', () => { tick = 0; wake(); });

  // key: the same three rectangles, drawn large
  root.querySelectorAll('canvas.key').forEach(c => {
    const g = +c.dataset.gap, q = c.getContext('2d'); c.width = 112; c.height = 72;
    q.globalCompositeOperation = 'lighter';
    ['#00f', '#0f0', '#f00'].forEach((f, i) => { q.fillStyle = f; q.globalAlpha = +c.dataset.light; q.fillRect(28 + (i - 1) * g, 14 + (i - 1) * g * .3, 56, 44); });
  });
  sel = plates.length ? byId.get(plates[0].id) : cells[0]; show(sel);
  draw();
}
