// The glass plate: three stacked exposures slide together under blue, green and red light.
import { $, $$, calm, clamp, lerp, ramp, smooth, inOut, loadImage, tint, LIGHT, fit, loop, near, media } from './util.js';

const PLATE = 933, W = 1280, H = 1088, FOCUS = { x: 205, y: 850, r: 165 };

export function plate(root) {
  const cv = $('canvas', root), x = cv.getContext('2d'), input = $('input', root), steps = $$('.steps li', root), out = $('output', root);
  let s = 0, shown = 0, touched = false, hint = 0, im = null;

  const say = () => {
    const k = s < .12 ? 0 : s < .9 ? 1 : 2;
    steps.forEach((l, i) => l.classList.toggle('on', i === k));
    const t = ['Three grey pictures', 'Coming together', 'In register'][k];
    input.setAttribute('aria-valuetext', t); out.textContent = t;
    input.style.setProperty('--v', s);
  };
  input.addEventListener('input', () => { touched = true; s = +input.value; say(); wake(); });
  // drag on the picture with a mouse
  cv.addEventListener('pointerdown', e => {
    if (e.pointerType !== 'mouse' || e.button) return;
    const x0 = e.clientX, y0 = e.clientY, s0 = s, len = cv.clientHeight * .6;
    cv.setPointerCapture(e.pointerId); cv.classList.add('drag'); touched = true;
    const top = e.offsetY < cv.clientHeight / 2 ? 1 : -1;       // pull either end towards the middle
    const move = v => { s = clamp(s0 + ((v.clientY - y0) * top + (v.clientX - x0)) / len); input.value = s; say(); wake(); };
    const up = () => { cv.removeEventListener('pointermove', move); cv.classList.remove('drag'); };
    cv.addEventListener('pointermove', move); cv.addEventListener('pointerup', up, { once: true }); cv.addEventListener('pointercancel', up, { once: true });
  });

  function draw() {
    const [w, h, r] = fit(cv);
    x.setTransform(r, 0, 0, r, 0, 0); x.clearRect(0, 0, w, h);
    if (!im) return;
    const rim = Math.max(6, w * .012), k = smooth(shown), gap = rim * .7;
    const w0 = Math.min(w - 2 * rim, (h - 2 * rim - 2 * gap) / 3 * W / H), w1 = Math.min(w - 2 * rim, (h - 2 * rim) * W / H);
    const pw = lerp(w0, w1, inOut(ramp(shown, .15, 1))), ph = pw * H / W, step = (ph + gap) * (1 - k);
    const cx = w / 2, cy = h / 2, y = i => cy - ph / 2 + (i - 1) * step;
    // the glass
    x.fillStyle = '#050807'; x.fillRect(cx - pw / 2 - rim, y(0) - rim, pw + 2 * rim, y(2) + ph - y(0) + 2 * rim);
    const c = smooth(ramp(shown, .04, .3));
    x.globalCompositeOperation = 'lighter';
    for (let i = 0; i < 3; i++) {
      if (c < 1) { x.globalAlpha = 1 - c; x.drawImage(im.grey[i], cx - pw / 2, y(i), pw, ph); }
      if (c > 0) { x.globalAlpha = c; x.drawImage(im.light[i], cx - pw / 2, y(i), pw, ph); }
    }
    x.globalAlpha = 1; x.globalCompositeOperation = 'source-over';
    // loupe on the thing that moved
    const z = smooth(ramp(shown, .93, 1));
    if (z > 0) {
      const sc = pw / W, fx = cx - pw / 2 + FOCUS.x * sc, fy = y(1) + FOCUS.y * sc, fr = FOCUS.r * sc;
      const R = pw * .235, lx = cx - pw / 2 + pw * .6, ly = y(1) + R + pw * .05;
      x.globalAlpha = z; x.lineWidth = 2; x.strokeStyle = '#fff';
      x.beginPath(); x.arc(fx, fy, fr, 0, 7); x.stroke();
      const an = Math.atan2(ly - fy, lx - fx);
      x.beginPath(); x.moveTo(fx + Math.cos(an) * fr, fy + Math.sin(an) * fr); x.lineTo(lx - Math.cos(an) * R, ly - Math.sin(an) * R); x.stroke();
      x.save(); x.beginPath(); x.arc(lx, ly, R, 0, 7); x.fillStyle = '#000'; x.fill(); x.clip();
      const q = R / FOCUS.r, bx = [lx - FOCUS.x * q, ly - (FOCUS.y - 540) * q, 860 * q, 548 * q];
      x.globalCompositeOperation = 'lighter'; im.close.forEach(c => x.drawImage(c, ...bx));
      x.restore();
      x.beginPath(); x.arc(lx, ly, R, 0, 7); x.stroke(); x.globalAlpha = 1;
    }
  }

  const wake = loop(cv, dt => {
    if (!im) return false;
    let goal = s;
    if (!touched && hint < 1 && !calm()) { hint = Math.min(1, hint + dt / 1.8); goal = .16 * Math.sin(hint * Math.PI); input.value = goal; input.style.setProperty('--v', goal); }
    shown = calm() ? goal : Math.abs(goal - shown) < .0006 ? goal : lerp(shown, goal, 1 - Math.exp(-dt * 16));
    draw();
    return shown !== goal || (!touched && hint < 1 && !calm());
  }, '-25%');

  say();
  near(root, async () => {
    const [e, d] = await Promise.all([0, 1].map(k => Promise.all([0, 1, 2].map(i => loadImage(k ? `css/img/detail-e${i}.webp` : media(PLATE, 'e' + i))))));
    im = { grey: e, light: e.map((q, i) => tint(q, LIGHT[i])), close: d.map((q, i) => tint(q, LIGHT[i])) };
    draw(); wake();
  });
}
