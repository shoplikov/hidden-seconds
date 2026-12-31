// Opening. One number, p (0..1), drives everything. Scrolling, holding and the keyboard all move p.
import { $, $$, calm, clamp, lerp, ramp, smooth, inOut, loadImage, tint, LIGHT, fit, loop, media } from './util.js';

const PLATE = 933, W = 1280, H = 1088;
const PATCH = { x: 0, y: 540, w: 860, h: 548 };        // sharper crop of the same scan, css/img/detail-e*.webp
const RUN = 9;                                          // seconds for a full hold
const FEATHER = 90;                                     // world px

export async function hero(root) {
  const cv = $('canvas', root), ctx = cv.getContext('2d', { alpha: false });
  const btn = $('.hold', root), arc = $('.hold circle.arc', root), lines = $$('[data-from]', root), tri = $('.tri', root);
  const word = $('.wordmark'), last = $('.line.last', root);
  let p = 0, shown = 0, holding = false, auto = false, downAt = 0, at = null, ready = false, wake = () => {};

  const range = () => root.offsetHeight - innerHeight;
  const read = () => { p = clamp((scrollY - root.offsetTop) / range()); wake(); };
  addEventListener('scroll', read, { passive: true });

  // ---- hold
  const press = () => { if (holding) return; auto = false; holding = true; downAt = performance.now(); at = p; btn.classList.add('on'); wake(); };
  const release = () => {
    if (!holding) return;
    holding = false; btn.classList.remove('on');
    if (performance.now() - downAt < 260) { auto = true; wake(); }     // a tap runs it to the end
  };
  btn.addEventListener('pointerdown', e => { if (e.button) return; btn.setPointerCapture(e.pointerId); press(); });
  for (const t of ['pointerup', 'pointercancel', 'lostpointercapture', 'blur']) btn.addEventListener(t, release);
  btn.addEventListener('contextmenu', e => e.preventDefault());
  btn.addEventListener('keydown', e => { if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); if (!e.repeat) press(); } });
  btn.addEventListener('keyup', e => { if (e.key === ' ' || e.key === 'Enter') release(); });
  btn.addEventListener('click', e => { if (e.detail === 0 && !holding && !auto) { at = p; auto = true; wake(); } });   // screen readers
  cv.addEventListener('pointerdown', e => { if (e.pointerType === 'mouse' && !e.button && p < .97) { press(); addEventListener('pointerup', release, { once: true }); } });
  for (const t of ['wheel', 'touchmove']) addEventListener(t, () => { auto = false; }, { passive: true });

  // ---- pictures
  const [e, d] = await Promise.all([
    Promise.all([0, 1, 2].map(i => loadImage(media(PLATE, 'e' + i)))),
    Promise.all([0, 1, 2].map(i => loadImage(`css/img/detail-e${i}.webp`))),
  ]);
  const et = e.map((im, i) => tint(im, LIGHT[i])), dt_ = d.map((im, i) => tint(im, LIGHT[i]));
  const off = document.createElement('canvas'), ox = off.getContext('2d');

  // weights of [colour, exposure 1, exposure 2, exposure 3]; they always add up to 1
  function mix(p) {
    const a = smooth(ramp(p, .05, .13)), b = smooth(ramp(p, .24, .33)), c = smooth(ramp(p, .46, .55)), z = smooth(ramp(p, .68, .77));
    return [1 - a + z, a * (1 - b), b * (1 - c), c * (1 - z)];
  }

  // camera: which part of the plate is on screen, as {x, y, s} (plate point at the top left, screen px per plate px)
  function near_(w, h) {
    if (w / h > 1.05) { const s = Math.max(h / 400, w / 850); return { s, x: 0, y: 1064 - h / s }; }
    const s = Math.min(h / 500, w / 190); return { s, x: 196 - w / s / 2, y: 738 - Math.max(228, h * .27) / s };
  }
  function far_(w, h) {
    if (w / h > 1.05) { const s = Math.min(h * .84 / H, w * (h < 520 ? .54 : .585) / W); return { s, x: -Math.max(24, w * .04) / s, y: -(h - H * s) / 2 / s }; }
    const room = Math.max(h * .25, last.offsetTop - 80);       // keep the plate above the closing text
    const s = Math.min(w / W, h * .56 / H, room / H); return { s, x: -(w - W * s) / 2 / s, y: -72 / s };
  }

  function layers(x, tinted, grey, m, box) {
    x.globalCompositeOperation = 'lighter';
    tinted.forEach(im => { if (m[0] > .002) { x.globalAlpha = Math.min(1, m[0]); x.drawImage(im, ...box); } });
    grey.forEach((im, i) => { if (m[i + 1] > .002) { x.globalAlpha = m[i + 1]; x.drawImage(im, ...box); } });
    x.globalAlpha = 1; x.globalCompositeOperation = 'source-over';
  }

  function draw() {
    const [w, h, r] = fit(cv), m = mix(shown);
    const a = near_(w, h), b = far_(w, h);
    let k = ramp(shown, .78, .95), veil = 0;
    if (calm()) { k = ramp(shown, .84, .89); veil = 1 - Math.abs(k * 2 - 1); k = k < .5 ? 0 : 1; } else k = inOut(k);
    // zoom evenly in log space, and keep the pan in step with the zoom
    const s = a.s * (b.s / a.s) ** k, q = a.s === b.s ? k : (1 / s - 1 / a.s) / (1 / b.s - 1 / a.s);
    const cam = { s, x: lerp(a.x, b.x, q), y: lerp(a.y, b.y, q) };
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = '#0a0e0d'; ctx.fillRect(0, 0, cv.width, cv.height);
    const box = (o) => [(o.x - cam.x) * s * r, (o.y - cam.y) * s * r, o.w * s * r, o.h * s * r];
    const full = box({ x: 0, y: 0, w: W, h: H });
    ctx.fillStyle = '#000'; ctx.fillRect(...full);
    layers(ctx, et, e, m, full);
    const sharp = 1 - ramp(k, .7, 1);
    if (sharp > 0) {
      if (off.width !== cv.width || off.height !== cv.height) { off.width = cv.width; off.height = cv.height; }
      const pb = box(PATCH);
      ox.globalCompositeOperation = 'source-over'; ox.clearRect(0, 0, off.width, off.height);
      ox.fillStyle = '#000'; ox.fillRect(...pb);
      layers(ox, dt_, d, m, pb);
      // feather the top and right edge of the crop into the plate
      const f = FEATHER * s * r;
      ox.globalCompositeOperation = 'destination-out';
      let g = ox.createLinearGradient(0, pb[1], 0, pb[1] + f); g.addColorStop(0, '#000'); g.addColorStop(1, 'transparent');
      ox.fillStyle = g; ox.fillRect(pb[0], pb[1] - 1, pb[2] + 1, f + 1);
      g = ox.createLinearGradient(pb[0] + pb[2] - f, 0, pb[0] + pb[2], 0); g.addColorStop(0, 'transparent'); g.addColorStop(1, '#000');
      ox.fillStyle = g; ox.fillRect(pb[0] + pb[2] - f, pb[1] - 1, f + 2, pb[3] + 2);
      ox.globalCompositeOperation = 'source-over';
      ctx.globalAlpha = sharp; ctx.drawImage(off, 0, 0); ctx.globalAlpha = 1;
    }
    if (veil > 0) { ctx.globalAlpha = veil; ctx.fillStyle = '#0a0e0d'; ctx.fillRect(0, 0, cv.width, cv.height); ctx.globalAlpha = 1; }

    // text follows the picture
    for (const l of lines) {
      const on = shown >= +l.dataset.from && shown < +l.dataset.to;
      if (l.classList.contains('on') !== on) l.classList.toggle('on', on);
    }
    const lit = m[0] > .5 ? '012' : String([1, 2, 3].reduce((x, i) => m[i] > m[x] ? i : x, 1) - 1);
    if (tri.dataset.lit !== lit) tri.dataset.lit = lit;
    root.classList.toggle('far', k > .02);
    root.classList.toggle('begun', shown > .03);
    btn.classList.toggle('done', shown > .97);
    arc.style.strokeDashoffset = 1 - shown;
    if (word) word.style.setProperty('--d', (4 * (1 - ramp(shown, .7, .95))).toFixed(2) + 'px');
  }

  wake = loop(root, dt => {
    if (!ready) return false;
    if (holding || auto) {
      at = clamp((at ?? p) + dt / RUN);
      p = at; scrollTo({ top: root.offsetTop + at * range(), behavior: 'instant' });
      if (at >= 1) { auto = false; }
    }
    shown = calm() ? p : Math.abs(p - shown) < .0004 ? p : lerp(shown, p, 1 - Math.exp(-dt * 11));
    draw();
    return holding || auto || shown !== p;
  });
  ready = true; read(); shown = p; draw();
  root.classList.add('ready');
  wake();
}
