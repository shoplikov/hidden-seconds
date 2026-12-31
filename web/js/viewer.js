// The viewer: one large plate, a time scrubber, four ways to look, zoom, pan and full screen.
import { $, $$, el, calm, clamp, lerp, loadImage, fit, loop, near, media, pad5, locScan } from './util.js';

const EXPOSURE = ['blue', 'green', 'red'];
const cache = new Map();                                // plate id -> {file: image or promise}

export function viewer(root, plates) {
  const stage = $('.stage', root), cv = $('canvas', stage), x = cv.getContext('2d', { alpha: false });
  const time = $('.time input', root), marks = $$('.marks button', root), play = $('.play', root), modes = $$('.modes button', root);
  const status = $('.status', root), label = $('.label', root), strip = $('.strip', root), wheel = $('.wheel', root), load = $('.load', stage);
  let cur = null, mode = 'moving', t = 0, playing = false, dir = 1, phase = 0, started = false, view = { z: 1, x: .5, y: .5 };

  // ---- loading: poster first, then a coarse set of frames, then the ones between
  function get(id, file) {
    let c = cache.get(id);
    if (!c) { cache.set(id, c = {}); if (cache.size > 3) cache.delete(cache.keys().next().value); }
    if (!c[file]) {
      c[file] = loadImage(media(id, file)).then(im => { c[file] = im; if (cur?.id === id) { progress(); tell(); wake(); } return im; }).catch(() => { c[file] = null; if (cur?.id === id) tell(); });
    }
    return c[file];
  }
  const have = (id, file) => { const v = cache.get(id)?.[file]; return v instanceof Image ? v : null; };
  const order = n => [0, n - 1, (n - 1) / 2, (n - 1) / 4, (n - 1) * 3 / 4].map(Math.round).concat([...Array(n).keys()]).filter((v, i, a) => a.indexOf(v) === i);
  const f2 = k => 'f' + String(k).padStart(2, '0');
  async function need() {
    const { id, frames } = cur;
    await get(id, 'ghost');
    if (cur.id !== id) return;
    if (mode === 'moving') {                              // the three exposures first, then the rest
      const [a, b, c, ...rest] = order(frames);
      await Promise.all([a, b, c].map(k => get(id, f2(k))));
      if (cur.id !== id || mode !== 'moving') return;
      rest.forEach(k => get(id, f2(k)));
    }
    if (mode === 'glass' || mode === 'speed') [0, 1, 2].forEach(i => get(id, 'e' + i));
    if (mode === 'speed') get(id, 'speed');
  }
  function progress() {
    let done = 0, all = 1;
    if (mode === 'moving') { all = cur.frames; for (let k = 0; k < all; k++) if (have(cur.id, f2(k))) done++; }
    else done = +(mode === 'usual' ? !!have(cur.id, 'ghost') : ['e0', 'e1', 'e2'].every(f => have(cur.id, f)));
    load.style.transform = `scaleX(${done / all})`; load.classList.toggle('done', done === all);
  }

  // ---- drawing
  function place(w, h) {
    const s = Math.min(w / cur.w, h / cur.h) * view.z, pw = cur.w * s, ph = cur.h * s;
    const px = pw <= w ? (w - pw) / 2 : clamp(w / 2 - view.x * pw, w - pw, 0), py = ph <= h ? (h - ph) / 2 : clamp(h / 2 - view.y * ph, h - ph, 0);
    if (pw > w) view.x = (w / 2 - px) / pw; else view.x = .5;
    if (ph > h) view.y = (h / 2 - py) / ph; else view.y = .5;
    return [px, py, pw, ph];
  }
  function draw() {
    const [w, h, r] = fit(cv);
    x.setTransform(1, 0, 0, 1, 0, 0); x.globalAlpha = 1; x.fillStyle = '#050807'; x.fillRect(0, 0, cv.width, cv.height);
    if (!cur) return;
    x.imageSmoothingQuality = 'high';
    const b = place(w * r, h * r), put = (im, a = 1) => { if (im && a > .003) { x.globalAlpha = a; x.drawImage(im, ...b); x.globalAlpha = 1; } };
    const id = cur.id;
    if (mode === 'moving') {
      const at = Math.abs(t - Math.round(t)) < .045 ? Math.round(t) : t;
      const u = at / 2 * (cur.frames - 1);
      let lo = Math.floor(u), hi = Math.ceil(u);
      while (lo >= 0 && !have(id, f2(lo))) lo--;
      while (hi < cur.frames && !have(id, f2(hi))) hi++;
      const A = lo >= 0 && have(id, f2(lo)), B = hi < cur.frames && have(id, f2(hi));
      if (A || B) { put(A || B); if (A && B && hi > lo) put(B, (u - lo) / (hi - lo)); } else put(have(id, 'ghost'));
    } else if (mode === 'glass') {
      put(have(id, 'e' + Math.round(t)) || have(id, 'ghost'));
    } else if (mode === 'speed') {
      const lo = Math.min(1, Math.floor(t));
      put(have(id, 'e' + lo) || have(id, 'ghost')); put(have(id, 'e' + (lo + 1)), t - lo);
      x.fillStyle = 'rgba(5,8,7,.5)'; x.fillRect(...b);
      put(have(id, 'speed'));
    } else put(have(id, 'ghost'));
  }

  // ---- words
  // '' when what the status line describes is on screen, else why it is not
  function missing(n, on) {
    const id = cur.id, last = cur.frames - 1;
    const want = mode === 'usual' ? ['ghost'] : mode === 'glass' ? ['e' + n] : mode === 'speed' ? ['e' + Math.min(1, Math.floor(t)), 'speed']
      : on ? [f2(Math.round(n * last / 2))] : [];
    let gone = want.filter(f => !have(id, f));
    if (mode === 'moving' && !on) {
      const u = t / 2 * last, near = [...Array(cur.frames).keys()].filter(k => have(id, f2(k)));
      if (!(near.some(k => k <= u) && near.some(k => k >= u))) gone = [f2(Math.floor(u)), f2(Math.ceil(u))];
    }
    if (!gone.length) return '';
    return gone.some(f => cache.get(id)?.[f] === null) ? 'This picture could not be loaded.' : 'Loading the pictures.';
  }
  let said = '';
  function tell() {
    const n = Math.round(t), on = Math.abs(t - n) < .045;
    let s;
    if (mode === 'usual') s = 'All three exposures at once. This is how the plate is normally shown.';
    else if (mode === 'glass') s = `Exposure ${n + 1}, through the ${EXPOSURE[n]} filter. This is the scan of the glass, lined up and with contrast adjusted. Nothing is inferred.`;
    else if (mode === 'speed') s = 'Colour shows direction. Stronger colour means faster. Measured by the computer, so it can be wrong.';
    else if (on) s = `Exposure ${n + 1}. The ${EXPOSURE[n]} channel is the real glass, apart from repaired dust and scratches. The other two are inferred.`;
    else s = `Between exposures ${Math.floor(t) + 1} and ${Math.floor(t) + 2}. Nobody recorded this moment. The computer inferred it.`;
    if (cur.preview && (mode === 'speed' || (mode === 'moving' && !on))) s += ' Preview: a simple stand-in, not the trained network.';
    s = missing(n, on) || s;
    if (s !== said) { said = s; status.textContent = s; status.dataset.lit = mode === 'usual' ? '012' : mode === 'speed' ? '' : mode === 'glass' || on ? n : ''; }
    marks.forEach((b, i) => { const a = mode !== 'usual' && (mode === 'glass' ? n === i : Math.abs(t - i) < .045); if (b.classList.contains('on') !== a) b.classList.toggle('on', a); });
    time.setAttribute('aria-valuetext', on ? `Exposure ${n + 1}, ${EXPOSURE[n]}` : `Between exposures ${Math.floor(t) + 1} and ${Math.floor(t) + 2}`);
  }
  function setT(v, from) {
    t = clamp(v, 0, 2);
    if (from !== 'input') time.value = t;
    time.style.setProperty('--v', t / 2);
    tell(); wake();
  }
  function setPlay(v) {
    playing = v;
    if (v) { if (mode === 'usual') setMode('moving'); phase = Math.acos(clamp(1 - t, -1, 1)); if (dir < 0) phase = 2 * Math.PI - phase; }
    play.setAttribute('aria-pressed', v); $('span', play).textContent = v ? 'Pause' : 'Play';
    wake();
  }
  function setMode(m) {
    mode = m; root.dataset.mode = m;
    modes.forEach(b => b.setAttribute('aria-pressed', b.dataset.mode === m));
    wheel.hidden = m !== 'speed';
    if (m === 'usual' && playing) setPlay(false);
    if (cur) { need(); progress(); tell(); wake(); }
  }

  const wake = loop(stage, dt => {
    if (playing && !document.hidden) {
      const ok = mode !== 'moving' || (have(cur.id, f2(0)) && have(cur.id, f2(cur.frames - 1)) && have(cur.id, f2((cur.frames - 1) >> 1)));
      if (ok) { phase = (phase + dt * Math.PI * 2 / 7) % (2 * Math.PI); dir = phase < Math.PI ? 1 : -1; t = 1 - Math.cos(phase); time.value = t; time.style.setProperty('--v', t / 2); tell(); }
    }
    draw();
    return playing;
  }, '0px');

  // ---- choosing a plate
  function open(id, { scroll = false, hash = true } = {}) {
    const p = plates.find(q => q.id === id);
    if (!p) return false;
    cur = p; view = { z: 1, x: .5, y: .5 }; zoomed();
    root.style.setProperty('--ar', p.w / p.h);
    cv.setAttribute('aria-label', `${p.title}. ${p.caption || 'Plate ' + pad5(id) + ' in time.'}`);
    label.replaceChildren(...[
      el('p', { className: 'no' }, `№ ${pad5(id)}`),
      el('h3', {}, p.title),
      p.title_ru && el('p', { className: 'ru', lang: 'ru' }, p.title_ru),
      (p.place || p.region || p.year) && el('p', { className: 'where' }, [p.place, p.region, p.year].filter((v, i, a) => v && a.indexOf(v) === i).join(', ')),
      p.caption && el('p', { className: 'cap' }, p.caption),
      p.speed >= .05 && el('p', { className: 'fact' }, `Fast parts move about ${p.speed.toFixed(1)}% of the frame width between two exposures.`),
      p.repaired > .0005 && el('p', { className: 'fact' }, `${(p.repaired * 100).toFixed(1)}% of the picture was marked as dust or scratches and repaired.`),
      p.preview && el('p', { className: 'fact warn' }, 'Preview. The motion here comes from a simple stand-in, not from the trained network.'),
      el('p', { className: 'src' }, el('a', { href: p.source_url || locScan(id) }, 'Scan at the Library of Congress')),
    ].filter(Boolean));
    const f = $('.focus', root); f.hidden = !p.focus;
    $$('button', strip).forEach(b => {
      const on = +b.dataset.id === id; b.setAttribute('aria-current', on);
      if (on) { const l = b.offsetLeft - (strip.clientWidth - b.offsetWidth) / 2; strip.scrollTo({ left: l, behavior: calm() || !started ? 'instant' : 'smooth' }); }
    });
    if (started) { need(); progress(); }
    tell(); wake();
    if (hash) history.replaceState(null, '', '#plate-' + pad5(id));
    if (scroll) { box.scrollIntoView({ behavior: calm() ? 'instant' : 'smooth', block: 'start' }); cv.focus({ preventScroll: true }); }
    dispatchEvent(new CustomEvent('plate', { detail: id }));
    return true;
  }

  // ---- zoom and pan
  const zoomed = () => { stage.classList.toggle('zoomed', view.z > 1.01); $('.fit', root).disabled = view.z <= 1.01; $('.tools .out', root).disabled = view.z <= 1.01; $('.tools .in', root).disabled = view.z >= 7.99; };
  function zoom(k, cx, cy) {                            // cx, cy in css px inside the stage: the point that stays put
    const w = cv.clientWidth, h = cv.clientHeight, [px, py, pw, ph] = place(w, h);
    cx ??= w / 2; cy ??= h / 2;
    const u = (cx - px) / pw, v = (cy - py) / ph, z = clamp(view.z * k, 1, 8), g = z / view.z;
    view = { z, x: (w / 2 - cx + u * pw * g) / (pw * g), y: (h / 2 - cy + v * ph * g) / (ph * g) };
    zoomed(); wake();
  }
  function pan(dx, dy) { const [, , pw, ph] = place(cv.clientWidth, cv.clientHeight); view.x -= dx / pw; view.y -= dy / ph; wake(); }
  function detail() {
    const f = cur.focus; if (!f) return;
    view = { z: 1, x: .5, y: .5 };
    const [, , pw, ph] = place(cv.clientWidth, cv.clientHeight);
    view = { z: clamp(Math.min(cv.clientWidth / (f.w * pw), cv.clientHeight / (f.h * ph)) * .92, 1, 8), x: f.x + f.w / 2, y: f.y + f.h / 2 };
    zoomed(); wake();
  }
  const pts = new Map(); let pinch = 0;
  cv.addEventListener('pointerdown', e => { if (e.button) return; if (view.z > 1.01 || pts.size) cv.setPointerCapture(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]); pinch = 0; });
  cv.addEventListener('pointermove', e => {
    const a = pts.get(e.pointerId); if (!a) return;
    if (pts.size === 1 && view.z > 1.01) pan(e.clientX - a[0], e.clientY - a[1]);
    pts.set(e.pointerId, [e.clientX, e.clientY]);
    if (pts.size === 2) {
      const [p, q] = [...pts.values()], d = Math.hypot(p[0] - q[0], p[1] - q[1]), b = cv.getBoundingClientRect();
      if (pinch) zoom(d / pinch, (p[0] + q[0]) / 2 - b.left, (p[1] + q[1]) / 2 - b.top);
      pinch = d;
    }
  });
  for (const n of ['pointerup', 'pointercancel', 'pointerleave']) cv.addEventListener(n, e => { if (n !== 'pointerleave' || !cv.hasPointerCapture(e.pointerId)) { pts.delete(e.pointerId); pinch = 0; } });
  cv.addEventListener('dblclick', e => view.z > 1.01 ? (view = { z: 1, x: .5, y: .5 }, zoomed(), wake()) : zoom(3, e.offsetX, e.offsetY));
  cv.addEventListener('wheel', e => { if (e.ctrlKey || e.metaKey || full()) { e.preventDefault(); zoom(Math.exp(-e.deltaY * (e.ctrlKey ? .008 : .002)), e.offsetX, e.offsetY); } }, { passive: false });
  cv.addEventListener('touchmove', e => { if (e.touches.length > 1 || view.z > 1.01) e.preventDefault(); }, { passive: false });

  // ---- full screen, with a fallback for phones that do not allow it
  const box = $('.room', root), full = () => document.fullscreenElement === box || box.classList.contains('full');
  async function toggleFull() {
    if (document.fullscreenElement) return document.exitFullscreen();
    if (box.classList.contains('full')) { box.classList.remove('full'); document.body.classList.remove('lock'); return mark(); }
    try { await box.requestFullscreen(); } catch { box.classList.add('full'); document.body.classList.add('lock'); mark(); }
  }
  const mark = () => { $('.big', root).setAttribute('aria-pressed', full()); $('.big span', root).textContent = full() ? 'Close' : 'Full screen'; wake(); };
  document.addEventListener('fullscreenchange', mark);
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && box.classList.contains('full')) toggleFull(); });

  // ---- controls
  time.addEventListener('input', () => { if (playing) setPlay(false); if (mode === 'usual') setMode('moving'); setT(+time.value, 'input'); });
  time.addEventListener('keydown', e => {
    const d = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[e.key];
    if (d) { e.preventDefault(); nudge(d); }
  });
  const nudge = d => { if (playing) setPlay(false); if (mode === 'usual') setMode('moving'); setT(mode === 'glass' ? Math.round(t) + d : t + d / (cur.frames - 1)); };
  marks.forEach((b, i) => b.addEventListener('click', () => { if (playing) setPlay(false); if (mode === 'usual') setMode('moving'); setT(i); }));
  play.addEventListener('click', () => setPlay(!playing));
  modes.forEach(b => b.addEventListener('click', () => { if (b.dataset.mode === 'glass') { if (playing) setPlay(false); setMode('glass'); setT(Math.round(t)); } else setMode(b.dataset.mode); }));
  $('.tools .in', root).addEventListener('click', () => zoom(1.6));
  $('.tools .out', root).addEventListener('click', () => zoom(1 / 1.6));
  $('.fit', root).addEventListener('click', () => { view = { z: 1, x: .5, y: .5 }; zoomed(); wake(); });
  $('.focus', root).addEventListener('click', detail);
  $('.big', root).addEventListener('click', toggleFull);
  cv.addEventListener('keydown', e => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const arrow = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (arrow) {
      if (view.z > 1.01 && e.shiftKey) pan(-arrow[0] * 60, -arrow[1] * 60); else if (arrow[0]) nudge(arrow[0]); else return;
    } else if (e.key === ' ') setPlay(!playing);
    else if ('1234'.includes(e.key)) modes[+e.key - 1].click();
    else if (e.key === '+' || e.key === '=') zoom(1.6);
    else if (e.key === '-') zoom(1 / 1.6);
    else if (e.key === '0') $('.fit', root).click();
    else if (e.key === 'f') toggleFull();
    else return;
    e.preventDefault();
  });

  // ---- strip of plates; thumbnails load when they come into view
  const lazy = new IntersectionObserver(es => es.forEach(e => {
    if (!e.isIntersecting) return;
    lazy.unobserve(e.target);
    const i = $('i', e.target), src = media(e.target.dataset.id, 'sprite');
    loadImage(src).then(im => { i.style.backgroundImage = `url(${im.src})`; i.style.backgroundSize = `${+e.target.dataset.n * 100}% 100%`; }).catch(() => {});
  }), { rootMargin: '200px' });
  strip.append(...plates.map(p => {
    const i = el('i'), b = el('button', { type: 'button', title: p.title }, i, el('span', { className: 'n' }, pad5(p.id)), el('span', { className: 'vh' }, p.title));
    b.dataset.id = p.id; b.dataset.n = p.frames; i.style.setProperty('--ar', p.w / p.h);
    const at = k => { i.style.backgroundPosition = `${k / (p.frames - 1) * 100}% 0`; };
    at((p.frames - 1) >> 1);
    b.addEventListener('pointermove', e => { if (e.pointerType === 'mouse') at(Math.round(clamp(e.offsetX / b.offsetWidth) * (p.frames - 1))); });
    b.addEventListener('pointerleave', () => at((p.frames - 1) >> 1));
    b.addEventListener('click', () => open(p.id));
    lazy.observe(b);
    return b;
  }));

  const m = /^#plate-(\d+)$/.exec(location.hash), want = m && +m[1];
  setMode('moving');
  if (!(want && open(want, { hash: false }))) open(plates[0].id, { hash: false });
  else requestAnimationFrame(() => strip.scrollIntoView({ behavior: 'instant' }));
  addEventListener('hashchange', () => {
    const h = /^#plate-(\d+)$/.exec(location.hash);
    if (h && open(+h[1], { hash: false })) strip.scrollIntoView({ behavior: 'instant' });
  });
  setT(0);
  near(root, () => { started = true; need(); progress(); }, '40%');
  // start gently, the first time the stage is on screen
  const first = new IntersectionObserver(e => { if (e.some(q => q.isIntersecting)) { first.disconnect(); if (!calm()) setPlay(true); } }, { threshold: .5 });
  first.observe(stage);
  return { open };
}
