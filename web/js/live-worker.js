// Runs TriTime in a worker so the page never freezes.
import * as ort from '../vendor/ort/ort.webgpu.min.mjs';
ort.env.wasm.wasmPaths = new URL('../vendor/ort/', import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
ort.env.logLevel = 'error';
let session, backend;

async function download(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`model file: ${r.status}`);
  const total = +r.headers.get('content-length') || 0, reader = r.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    postMessage({ type: 'progress', got, total });
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

async function open(url) {
  const bytes = await download(url);
  const gpu = self.navigator.gpu && await navigator.gpu.requestAdapter().catch(() => null);
  for (const ep of gpu ? ['webgpu', 'wasm'] : ['wasm']) {
    try {
      session = await ort.InferenceSession.create(bytes, { executionProviders: [ep] });
      backend = ep;
      return;
    } catch (e) { if (ep === 'wasm') throw e; }
  }
}

onmessage = async ({ data }) => {
  try {
    if (!session) await open(data.model);
    postMessage({ type: 'ready', backend });
    const x = new ort.Tensor('float32', data.x, [1, 3, data.h, data.w]);
    // real moments first, so there is something to watch early
    const order = backend === 'webgpu' ? data.order : data.order.filter(k => k % 2 === 0);   // the processor is slow: fewer frames
    for (const k of order) {
      const t0 = performance.now();
      const t = new ort.Tensor('float32', new Float32Array([2 * k / (data.n - 1)]), [1]);
      const { rgb } = await session.run({ x, t });
      const out = new Float32Array(rgb.data);
      postMessage({ type: 'frame', job: data.job, k, ms: performance.now() - t0, rgb: out }, [out.buffer]);
    }
    postMessage({ type: 'done', job: data.job });
  } catch (e) { postMessage({ type: 'error', message: String(e?.message || e) }); }
};
