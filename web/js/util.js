// Small shared helpers. No dependencies.
export const $ = (s, r = document) => r.querySelector(s);
export const $$ = (s, r = document) => [...r.querySelectorAll(s)];
export const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
export const lerp = (a, b, k) => a + (b - a) * k;
export const ramp = (v, a, b) => clamp((v - a) / (b - a));
export const smooth = k => k * k * (3 - 2 * k);
export const inOut = k => k < .5 ? 8 * k ** 4 : 1 - 8 * (1 - k) ** 4;
export const pad5 = n => String(n).padStart(5, '0');

const rm = matchMedia('(prefers-reduced-motion: reduce)');
export const calm = () => rm.matches;

/** File URL for one plate, relative to the page. */
export const media = (id, file) => `media/${pad5(id)}/${file}.webp`;
/** Scan at the Library of Congress. */
export const locScan = id => `https://tile.loc.gov/storage-services/service/pnp/prok/${pad5(Math.floor(id / 100) * 100)}/${pad5(id)}v.jpg`;

export async function loadImage(src) {
  const im = new Image();
  im.decoding = 'async';
  im.src = src;
  await im.decode();
  return im;
}

/** Same picture seen through one filter: pure red, green or blue. */
export function tint(im, colour) {
  const c = document.createElement('canvas');
  c.width = im.naturalWidth || im.width; c.height = im.naturalHeight || im.height;
  const x = c.getContext('2d');
  x.drawImage(im, 0, 0);
  x.globalCompositeOperation = 'multiply';
  x.fillStyle = colour;
  x.fillRect(0, 0, c.width, c.height);
  return c;
}
/** Filter light in exposure order: blue, green, red. */
export const LIGHT = ['#00f', '#0f0', '#f00'];

/** Match the backing store to the CSS box. Returns [cssWidth, cssHeight, ratio]. */
export function fit(canvas, maxRatio = 2) {
  const r = Math.min(devicePixelRatio || 1, maxRatio), w = canvas.clientWidth, h = canvas.clientHeight;
  const W = Math.round(w * r), H = Math.round(h * r);
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  return [w, h, r];
}

/** Calls draw(dtSeconds, now) on animation frames, only while the element is on screen and draw() returns true. */
export function loop(el, draw, margin = '10%') {
  let seen = false, id = 0, last = 0;
  const tick = now => {
    id = 0;
    const dt = last ? Math.min(.05, (now - last) / 1000) : 1 / 60;
    const more = draw(dt, now);
    last = more ? now : 0;
    if (more) wake();
  };
  const wake = () => { if (seen && !id) id = requestAnimationFrame(tick); };
  new IntersectionObserver(e => {
    seen = e[e.length - 1].isIntersecting;
    if (seen) wake(); else last = 0;
  }, { rootMargin: margin }).observe(el);
  new ResizeObserver(wake).observe(el);
  return wake;
}

/** Runs fn once, when the element comes near the screen. */
export function near(el, fn, margin = '60%') {
  const o = new IntersectionObserver(e => { if (e.some(x => x.isIntersecting)) { o.disconnect(); fn(); } }, { rootMargin: margin });
  o.observe(el);
}

export async function json(url) {
  try { const r = await fetch(url, { cache: 'no-cache' }); return r.ok ? await r.json() : null; } catch { return null; }
}

export function el(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k in n && k !== 'list') n[k] = v; else n.setAttribute(k, v);
  }
  n.append(...kids.filter(k => k != null));
  return n;
}
