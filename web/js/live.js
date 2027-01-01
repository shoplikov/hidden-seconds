// "Make your own plate": three filtered exposures from the webcam (or a video file), then time restored in the browser.
const W = 352, H = 256, N = 9, ORDER = [0, 4, 8, 2, 6, 1, 3, 5, 7];
const FILTERS = ['blue', 'green', 'red'], GAP = 700;
const wait = ms => new Promise(r => setTimeout(r, ms));
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; return e; };

export function mountLive(root, { model = 'model/tritime.onnx' } = {}) {
  root.hidden = false;
  root.innerHTML = `<div class="wrap">
    <div class="live-text"><h2>Make your own plate</h2>
    <p>Hold still, then wave a hand. Your camera takes three exposures, blue, green and red, one after another, as his camera did. The network then runs on this device. No picture leaves it.</p>
    <div class="live-actions"><button type="button" class="live-shoot">Use my camera</button>
    <label class="live-file">Use a video file<input type="file" accept="video/*"></label></div>
    <p class="live-status" role="status" aria-live="polite"></p></div>
    <div class="live-stage"><figure><canvas class="live-in" width="${W}" height="${H}"></canvas><figcaption>Three exposures stacked</figcaption></figure>
    <figure><canvas class="live-out" width="${W}" height="${H}"></canvas><figcaption>Time restored</figcaption></figure></div></div>`;
  const $ = s => root.querySelector(s), status = $('.live-status'), shoot = $('.live-shoot'), file = $('.live-file input');
  const cin = $('.live-in').getContext('2d'), cout = $('.live-out').getContext('2d');
  const grab = document.createElement('canvas'); grab.width = W; grab.height = H;
  const g = grab.getContext('2d', { willReadFrequently: true });
  let worker, frames = [], job = 0, stream, raf = 0, busy = false;

  const lock = v => { busy = v; shoot.disabled = v; file.disabled = v; };
  function read(video, mirror) {                      // centre crop to the plate's shape
    const s = Math.max(W / video.videoWidth, H / video.videoHeight), w = video.videoWidth * s, h = video.videoHeight * s;
    g.setTransform(mirror ? -1 : 1, 0, 0, 1, mirror ? W : 0, 0);
    g.drawImage(video, (W - w) / 2, (H - h) / 2, w, h);
    g.setTransform(1, 0, 0, 1, 0, 0);
    return g.getImageData(0, 0, W, H).data;
  }
  function tint(px, c) {                              // show one exposure through its filter
    const im = cin.createImageData(W, H), k = 2 - c;
    for (let i = 0; i < px.length; i += 4) { im.data[i + k] = px[i + k]; im.data[i + 3] = 255; }
    cin.putImageData(im, 0, 0);
  }
  function loop() {
    cancelAnimationFrame(raf);
    const t0 = performance.now(), still = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const tick = now => {
      const have = frames.map((f, i) => f && i).filter(i => i !== undefined && i !== null);
      if (have.length) {
        const p = still ? 0 : (1 - Math.cos((now - t0) / 1400 * Math.PI)) / 2, want = p * (N - 1);
        cout.putImageData(frames[have.reduce((a, b) => Math.abs(b - want) < Math.abs(a - want) ? b : a)], 0, 0);
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
  }
  function run(shots) {
    const x = new Float32Array(3 * W * H), im = cin.createImageData(W, H);
    for (let c = 0; c < 3; c++) for (let i = 0; i < W * H; i++) {
      const v = shots[c][i * 4 + 2 - c]; x[c * W * H + i] = v / 255; im.data[i * 4 + 2 - c] = v; im.data[i * 4 + 3] = 255;
    }
    cin.putImageData(im, 0, 0);
    frames = new Array(N).fill(null); cout.clearRect(0, 0, W, H); loop();
    if (!worker) {
      worker = new Worker(new URL('./live-worker.js', import.meta.url), { type: 'module' });
      worker.onerror = () => fail('This browser could not start the network.');
      worker.onmessage = ({ data: m }) => {
        if (m.type === 'progress') status.textContent = `Loading the network: ${(m.got / 1e6).toFixed(0)} MB${m.total ? ` of ${(m.total / 1e6).toFixed(0)}` : ''}`;
        if (m.type === 'ready') status.textContent = m.backend === 'webgpu' ? 'Restoring time on this device.' : 'Restoring time on your processor. This can take a minute.';
        if (m.type === 'frame' && m.job === job) {
          const f = new ImageData(W, H), n = W * H;
          for (let i = 0; i < n; i++) { for (let c = 0; c < 3; c++) f.data[i * 4 + 2 - c] = m.rgb[c * n + i] * 255; f.data[i * 4 + 3] = 255; }
          frames[m.k] = f; if (m.ms > 1200) status.textContent = 'Restoring time. This device is slow at it, so give it about a minute.';
        }
        if (m.type === 'done' && m.job === job) { status.textContent = 'Done. Try a faster or a slower wave.'; lock(false); }
        if (m.type === 'error') fail(`The network stopped: ${m.message}`);
      };
    }
    worker.postMessage({ x, w: W, h: H, n: N, order: ORDER, job: ++job, model: new URL(model, document.baseURI).href }, [x.buffer]);
  }
  async function example() {                          // before the first plate: one of the 1900s plates, already restored
    const pic = name => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = `media/00713/${name}.webp`; });
    const crop = (i, c) => { const w = i.naturalWidth * .5, h = w * H / W; c.drawImage(i, i.naturalWidth * .46, i.naturalHeight * .06, w, h, 0, 0, W, H); };
    const [ghost, ...fs] = await Promise.all(['ghost', 'f00', 'f03', 'f06', 'f09', 'f12'].map(pic));
    if (job || busy) return;
    crop(ghost, cin);
    frames = new Array(N).fill(null);
    fs.forEach((f, k) => { crop(f, g); frames[k * 2] = g.getImageData(0, 0, W, H); });
    status.textContent = 'Shown now: smoke from plate 00713.'; loop();
  }
  new IntersectionObserver((e, o) => { if (e[0].isIntersecting) { o.disconnect(); example().catch(() => {}); } }, { rootMargin: '300px' }).observe(root);

  function fail(text) { status.textContent = text; worker?.terminate(); worker = null; lock(false); }

  shoot.addEventListener('click', async () => {
    if (busy) return;
    lock(true);
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' } });
    } catch { lock(false); status.textContent = 'No camera access. You can use a video file instead.'; return; }
    try {
      const v = el('video'); v.muted = v.playsInline = true; v.srcObject = stream; await v.play();
      for (let s = 3; s; s--) {
        status.textContent = `Get ready to move: ${s}`;
        const end = performance.now() + 700;
        while (performance.now() < end) { read(v, true); cin.drawImage(grab, 0, 0); await wait(40); }
      }
      const shots = [];
      for (let c = 0; c < 3; c++) { shots.push(read(v, true).slice()); tint(shots[c], c); status.textContent = `Exposure ${c + 1} of 3: ${FILTERS[c]}`; if (c < 2) await wait(GAP); }
      run(shots);
    } catch { fail('The camera stopped before the plate was finished.'); }
    finally { stream.getTracks().forEach(t => t.stop()); }
  });
  file.addEventListener('change', async () => {
    const f = file.files[0]; file.value = '';
    if (!f || busy) return;
    lock(true);
    const v = el('video'), url = URL.createObjectURL(f); v.muted = v.playsInline = true; v.preload = 'auto'; v.src = url;
    const on = name => new Promise((ok, no) => { v.addEventListener(name, ok, { once: true }); v.addEventListener('error', no, { once: true }); });
    try {
      await on('loadeddata');
      const d = v.duration, gap = Math.min(GAP / 1000, d / 4), start = Math.max(0, d / 2 - gap), shots = [];
      for (let c = 0; c < 3; c++) { const s = on('seeked'); v.currentTime = start + c * gap + 1e-3; await s; shots.push(read(v, false).slice()); }
      run(shots);
    } catch { fail('This video could not be read. An MP4 or WebM file works best.'); }
    finally { URL.revokeObjectURL(url); }
  });
  return { run };
}
