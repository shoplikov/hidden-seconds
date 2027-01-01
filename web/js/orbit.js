// Aircraft in satellite pictures: the same colour ghosts, with a known clock.
import { $, $$, el, fit, loop, near, loadImage, calm, clamp } from './util.js';

const NAME = ['blue', 'green', 'red'], kmh = v => Math.round(v * 3.6), file = (p, k) => `media/sat/${p.key}-${k}.webp`;

export function orbit(root, data) {
  const { show, points, sum } = data, cv = $('.sky-stage canvas', root), x = cv.getContext('2d'), pick = $('.sky-pick', root), bar = $('.modes', root), cache = new Map();
  let now = 0, mode = 'ghost', im = null, timer = 0;

  $$('[data-n]', root).forEach(n => { const v = sum[n.dataset.n]; n.textContent = typeof v === 'number' ? v.toLocaleString('en') : v; });
  const load = p => { if (!cache.has(p.key)) cache.set(p.key, Promise.all(['ghost', 'e0', 'e1', 'e2'].map(k => loadImage(file(p, k))))); return cache.get(p.key); };
  const steps = p => p.order > 0 ? [0, 1, 2] : [2, 1, 0];      // some detector strips see red first

  function buttons() {
    const p = show[now];
    bar.replaceChildren(el('button', { type: 'button', 'aria-pressed': String(mode === 'ghost'), onclick: () => set('ghost') }, 'As downloaded'),
      ...steps(p).map((c, i) => el('button', { type: 'button', className: 'bgr'[c], 'aria-pressed': String(mode === c), onclick: () => set(c) }, el('i'), `Moment ${i + 1}`)),
      el('button', { type: 'button', className: 'sky-play', 'aria-pressed': String(!!timer), onclick: play }, timer ? 'Stop' : 'Play'));
  }
  function set(m, keep) { if (!keep) stop(); mode = m; buttons(); wake(); }
  function stop() { clearInterval(timer); timer = 0; }
  function play() {
    if (timer) { stop(); return buttons(); }
    const o = steps(show[now]); let i = 0; set(o[0]);
    timer = setInterval(() => { i = (i + 1) % 3; mode = o[i]; paint(); wake(); }, calm() ? 1600 : 650); buttons();
  }
  const paint = () => [...bar.children].slice(1, 4).forEach((b, i) => b.setAttribute('aria-pressed', String(steps(show[now])[i] === mode)));

  function draw() {
    const [w, h, r] = fit(cv); x.setTransform(r, 0, 0, r, 0, 0); x.clearRect(0, 0, w, h); if (!im) return;
    const p = show[now], cut = .62, S = 512, a = S * cut, mid = p.at[1], sx = clamp(mid[0] * S - a / 2, 0, S - a), sy = clamp(mid[1] * S - a / 2, 0, S - a);
    x.imageSmoothingQuality = 'high'; x.drawImage(im[mode === 'ghost' ? 0 : mode + 1], sx, sy, a, a, 0, 0, w, h);
    const k = w / a, P = p.at.map(q => [(q[0] * S - sx) * k, (q[1] * S - sy) * k]);
    x.lineWidth = 2; x.strokeStyle = '#fff'; x.fillStyle = '#fff';
    if (mode === 'ghost') {
      // a measuring line beside the ghosts, from the blue one to the red one
      const [b, , d] = P, L = Math.hypot(d[0] - b[0], d[1] - b[1]); let nx = -(d[1] - b[1]) / L, ny = (d[0] - b[0]) / L; if (nx < 0) { nx = -nx; ny = -ny; }
      const o = w * .075, A = [b[0] + nx * o, b[1] + ny * o], B = [d[0] + nx * o, d[1] + ny * o], t = 7;
      x.beginPath(); x.moveTo(...A); x.lineTo(...B);
      for (const e of [A, B]) { x.moveTo(e[0] - nx * t, e[1] - ny * t); x.lineTo(e[0] + nx * t, e[1] + ny * t); }
      x.stroke(); x.font = '600 19px Text, sans-serif'; const s = `${p.gap} m`, tw = x.measureText(s).width;
      const tx = clamp((A[0] + B[0]) / 2 + nx * 14, 8, w - tw - 16), ty = (A[1] + B[1]) / 2 + ny * 14 + 6;
      x.fillStyle = 'rgba(10,14,13,.78)'; x.fillRect(tx - 6, ty - 19, tw + 12, 27); x.fillStyle = '#fff'; x.fillText(s, tx, ty);
    } else { x.beginPath(); x.arc(...P[mode], w * .06, 0, 7); x.globalAlpha = .55; x.stroke(); x.globalAlpha = 1; }
  }
  const wake = loop(cv, () => { draw(); return false; });

  async function open(i) {
    stop(); now = i; mode = 'ghost'; im = null; const p = show[i];
    [...pick.children].forEach((b, j) => b.setAttribute('aria-pressed', String(i === j))); buttons();
    $('.sky-what', root).textContent = p.type; $('.sky-where', root).textContent = `${p.where}, ${p.date}`;
    $('.sky-ours', root).textContent = kmh(p.speed); $('.sky-true', root).textContent = kmh(p.record);
    $('.sky-head', root).textContent = `Direction: ${Math.round(p.heading)}° from the colours, ${Math.round(p.track)}° in the record. Height: ${(p.alt / 1000).toFixed(1)} km.`; $('.sky-net', root).textContent = p.bad ? 'This one went wrong. The spots are right, but the plane is near the edge of a detector strip and we read the colour order backwards. So the direction is reversed and the speed is nonsense.' : 'The single white plane is made by the same network as the 1910 plates. It never saw a satellite picture in training.';
    cv.setAttribute('aria-label', `${p.type} over ${p.where}. In the downloaded picture it appears three times, in blue, green and red, ${p.gap} metres from first to last.`);
    const q = await load(p); if (now === i) { im = q; wake(); }
  }
  pick.replaceChildren(...show.map((p, i) => el('button', { type: 'button', 'aria-pressed': 'false', 'aria-label': `${p.type}, ${p.where}`, onclick: () => open(i) }, el('img', { src: file(p, 'ghost'), alt: '', loading: 'lazy', width: 84, height: 84 }))));
  near(root, () => open(0)); new ResizeObserver(() => scatter()).observe($('.sky-plot', root));

  // measured against recorded speed: one dot per plane
  function scatter() {
    const box = $('.sky-plot', root), W = box.clientWidth, H = Math.min(440, Math.max(300, W * .8)); if (!W) return;
    const l = 52, b = 48, t = 12, e = 14, top = Math.ceil(Math.max(...points.flatMap(p => [p[0], p[1]])) * 3.6 / 200) * 200, X = v => l + v / top * (W - l - e), Y = v => H - b - v / top * (H - b - t), g = [];
    const n = (k, a, s) => { const q = document.createElementNS('http://www.w3.org/2000/svg', k); for (const i in a) q.setAttribute(i, a[i]); if (s) q.textContent = s; return q; };
    for (let v = 0; v <= top; v += 200) g.push(n('line', { x1: l, x2: W - e, y1: Y(v), y2: Y(v), class: 'grid' }), n('text', { x: l - 9, y: Y(v) + 5, 'text-anchor': 'end' }, v), ...(v && (W > 520 || v % 400 === 0) ? [n('text', { x: X(v), y: H - b + 22, 'text-anchor': 'middle' }, v)] : []));
    g.push(n('line', { x1: X(0), y1: Y(0), x2: X(top), y2: Y(top), class: 'same' }), n('text', { x: W - e, y: H - 4, 'text-anchor': 'end' }, 'Flight record, km/h'), n('text', { x: l + 8, y: t + 18 }, 'Measured, km/h'));
    const dots = points.map(p => n('circle', { cx: X(p[1] * 3.6), cy: Y(p[0] * 3.6), r: 4.5, class: 'pt' })), svg = n('svg', { width: W, height: H, role: 'img', 'aria-label': `${points.length} planes. Speed measured from colour ghosts against speed in the flight record. Most dots lie close to the diagonal.` });
    svg.append(...g, ...dots); box.replaceChildren(svg); const tip = el('p', { className: 'sky-tip', hidden: true }); box.append(tip);
    svg.onpointermove = ev => {
      const r = svg.getBoundingClientRect(), px = ev.clientX - r.left, py = ev.clientY - r.top; let best = 24, i = -1;
      dots.forEach((d, j) => { const q = Math.hypot(d.cx.baseVal.value - px, d.cy.baseVal.value - py); if (q < best) { best = q; i = j; } });
      dots.forEach((d, j) => d.classList.toggle('on', j === i)); tip.hidden = i < 0; if (i < 0) return;
      const p = points[i]; tip.textContent = `${p[2] || 'Aircraft'}: measured ${kmh(p[0])}, record ${kmh(p[1])} km/h`;
      tip.style.transform = `translate(${clamp(dots[i].cx.baseVal.value - tip.offsetWidth / 2, 0, W - tip.offsetWidth)}px,${Math.max(0, dots[i].cy.baseVal.value - 48)}px)`;
    };
    svg.onpointerleave = () => { tip.hidden = true; dots.forEach(d => d.classList.remove('on')); };
  }
}
