// Runs the model in a background thread: downloads it once (the browser keeps a copy), turns a photo into the
// model's input exactly as the Python version does, and returns the probability of each of the 48 focal-length bins.
//
// The input matches modeling.Letterbox + ToTensor + Normalize: the longest side resized to 392 px with Pillow's
// bicubic filter (ported below, including its fixed-point rounding), padded to a square, scaled to 0-1 and
// normalised. The model file already averages the photo with its mirror image, as predict_image does.
//
// It runs on the graphics card (WebGPU) where the browser offers it: about a second per photo. Otherwise it runs on
// the processor (WebAssembly), which takes about 10 seconds on a fast desktop and longer on a phone.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
ort.env.logLevel = "error";  // not the routine notes about which steps run on the processor

let session = null;
let cfg = null;

self.onmessage = async ({ data: msg }) => {
  try {
    if (msg.type === "init") await init(msg);
    else if (msg.type === "run") await run(msg);
  } catch (err) {
    self.postMessage({ type: "error", id: msg.id, message: String(err && err.message || err) });
  }
};

async function init(msg) {
  cfg = msg;
  const bytes = await download(msg.modelUrl, msg.modelBytes, msg.cacheName);
  self.postMessage({ type: "preparing" });
  const t = performance.now();
  // The weights are stored in 8 bits; turn them into 32-bit floats once, when the model is loaded.
  const options = { graphOptimizationLevel: "all", extra: { session: { disable_quant_qdq: "1" } } };
  let backend = "wasm";
  if (msg.backend !== "wasm" && await hasGpu()) {
    try {
      session = await ort.InferenceSession.create(bytes, { ...options, executionProviders: ["webgpu"] });
      const s = cfg.size;  // the first run sets up the graphics card; do it now rather than on the first photo
      await session.run({ image: new ort.Tensor("float32", new Float32Array(3 * s * s), [1, 3, s, s]) });
      backend = "webgpu";
    } catch (err) {
      console.warn("WebGPU didn't work, using the processor instead:", err);
      session = null;
    }
  }
  if (!session) session = await ort.InferenceSession.create(bytes, { ...options, executionProviders: ["wasm"] });
  self.postMessage({ type: "ready", backend, ms: performance.now() - t, threads: ort.env.wasm.numThreads });
}

async function hasGpu() {
  try { return !!(navigator.gpu && await navigator.gpu.requestAdapter()); } catch { return false; }
}

// --- the model file: from the browser's cache if it's there, else downloaded with progress -------------------------
async function download(url, expected, cacheName) {
  const cache = "caches" in self ? await caches.open(cacheName).catch(() => null) : null;
  if (cache) {
    for (const name of await caches.keys()) {  // copies of older versions of the model
      if (name.startsWith("focal-model-") && name !== cacheName) await caches.delete(name);
    }
    const hit = await cache.match(url);
    if (hit) {
      self.postMessage({ type: "progress", got: expected, total: expected, cached: true });
      return new Uint8Array(await hit.arrayBuffer());
    }
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`the model could not be downloaded (HTTP ${res.status})`);
  const total = Number(res.headers.get("content-length")) || expected;
  const reader = res.body.getReader();
  const parts = [];
  let got = 0, last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    if (got - last > 512 * 1024) { self.postMessage({ type: "progress", got, total }); last = got; }
  }
  const bytes = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { bytes.set(p, o); o += p.length; }
  if (expected && got !== expected) throw new Error(`the model download was incomplete (${got} of ${expected} bytes)`);
  if (cache) await cache.put(url, new Response(bytes, { headers: { "content-type": "application/octet-stream" } })).catch(() => {});
  self.postMessage({ type: "progress", got, total: got });
  return bytes;
}

// --- one photo ------------------------------------------------------------------------------------------------------
async function run({ id, bitmap, debug }) {
  const t0 = performance.now();
  const size = cfg.size;
  const rgb = letterbox(bitmap, size, cfg.fill);
  bitmap.close();
  const x = normalise(rgb, size, cfg.mean, cfg.std);
  const t1 = performance.now();
  const out = await session.run({ image: new ort.Tensor("float32", x, [1, 3, size, size]) });
  const probs = Float32Array.from(out.probs.data);
  const t2 = performance.now();
  const reply = { type: "result", id, probs, ms: { prepare: t1 - t0, model: t2 - t1 } };
  if (debug) reply.rgb = rgb;
  self.postMessage(reply);
}

// Python's round(): halves go to the even neighbour.
function roundHalfEven(v) {
  const f = Math.floor(v), d = v - f;
  return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1);
}

// Pillow's bicubic filter (a = -0.5) and its 8-bit fixed-point coefficients (libImaging/Resample.c).
const PRECISION_BITS = 32 - 8 - 2;
const ONE = 2 ** PRECISION_BITS;

function bicubic(x) {
  const a = -0.5;
  x = Math.abs(x);
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
  return 0;
}

function coefficients(inSize, outSize) {
  const scale = inSize / outSize;
  const filterscale = Math.max(scale, 1);
  const support = 2 * filterscale;
  const ksize = Math.ceil(support) * 2 + 1;
  const kk = new Int32Array(outSize * ksize);
  const bounds = new Int32Array(outSize * 2);
  const w = new Float64Array(ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const ss = 1 / filterscale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    let ww = 0;
    for (let x = 0; x < xmax; x++) { w[x] = bicubic((x + xmin - center + 0.5) * ss); ww += w[x]; }
    for (let x = 0; x < xmax; x++) {
      const k = ww !== 0 ? w[x] / ww : w[x];
      kk[xx * ksize + x] = k < 0 ? Math.trunc(-0.5 + k * ONE) : Math.trunc(0.5 + k * ONE);
    }
    bounds[2 * xx] = xmin;
    bounds[2 * xx + 1] = xmax;
  }
  return { kk, bounds, ksize };
}

function clip8(v) {
  if (v >= ONE * 256) return 255;
  if (v <= 0) return 0;
  return Math.floor(v / ONE);
}

// Longest side to `size` px (Pillow bicubic: horizontal pass, then vertical), centred on a `fill`-coloured square.
// The photo is read in strips, so a large photo never needs one huge canvas (phones limit canvas size).
function letterbox(bitmap, size, fill) {
  const W = bitmap.width, H = bitmap.height;
  const s = size / Math.max(W, H);
  const nw = Math.max(1, roundHalfEven(W * s)), nh = Math.max(1, roundHalfEven(H * s));

  // horizontal pass: W x H -> nw x H (skipped when the width doesn't change, as in Pillow)
  const mid = new Uint8Array(nw * H * 3);
  const hc = nw !== W ? coefficients(W, nw) : null;
  const strip = Math.max(1, Math.min(H, Math.floor(4_000_000 / W)));
  const canvas = new OffscreenCanvas(W, strip);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = false;
  for (let y0 = 0; y0 < H; y0 += strip) {
    const sh = Math.min(strip, H - y0);
    ctx.clearRect(0, 0, W, strip);
    ctx.drawImage(bitmap, 0, y0, W, sh, 0, 0, W, sh);
    const px = ctx.getImageData(0, 0, W, sh).data;
    for (let y = 0; y < sh; y++) {
      const row = y * W * 4, out = (y0 + y) * nw * 3;
      if (!hc) {
        for (let x = 0; x < W; x++) for (let c = 0; c < 3; c++) mid[out + x * 3 + c] = px[row + x * 4 + c];
        continue;
      }
      for (let xx = 0; xx < nw; xx++) {
        const xmin = hc.bounds[2 * xx], n = hc.bounds[2 * xx + 1], k = xx * hc.ksize;
        let r = ONE / 2, g = ONE / 2, b = ONE / 2;
        for (let x = 0; x < n; x++) {
          const p = row + (xmin + x) * 4, w = hc.kk[k + x];
          r += px[p] * w; g += px[p + 1] * w; b += px[p + 2] * w;
        }
        mid[out + xx * 3] = clip8(r); mid[out + xx * 3 + 1] = clip8(g); mid[out + xx * 3 + 2] = clip8(b);
      }
    }
  }

  // vertical pass: nw x H -> nw x nh, written straight into the padded square
  const sq = new Uint8Array(size * size * 3);
  for (let i = 0; i < size * size; i++) { sq[i * 3] = fill[0]; sq[i * 3 + 1] = fill[1]; sq[i * 3 + 2] = fill[2]; }
  const ox = Math.floor((size - nw) / 2), oy = Math.floor((size - nh) / 2);
  const vc = nh !== H ? coefficients(H, nh) : null;
  for (let yy = 0; yy < nh; yy++) {
    const out = ((oy + yy) * size + ox) * 3;
    if (!vc) { sq.set(mid.subarray(yy * nw * 3, (yy + 1) * nw * 3), out); continue; }
    const ymin = vc.bounds[2 * yy], n = vc.bounds[2 * yy + 1], k = yy * vc.ksize;
    for (let xx = 0; xx < nw; xx++) {
      let r = ONE / 2, g = ONE / 2, b = ONE / 2;
      for (let y = 0; y < n; y++) {
        const p = ((ymin + y) * nw + xx) * 3, w = vc.kk[k + y];
        r += mid[p] * w; g += mid[p + 1] * w; b += mid[p + 2] * w;
      }
      sq[out + xx * 3] = clip8(r); sq[out + xx * 3 + 1] = clip8(g); sq[out + xx * 3 + 2] = clip8(b);
    }
  }
  return sq;
}

// ToTensor + Normalize, in 32-bit floats like PyTorch: (v / 255 - mean) / std, channels first.
function normalise(rgb, size, mean, std) {
  const n = size * size;
  const x = new Float32Array(3 * n);
  const m = mean.map(Math.fround), s = std.map(Math.fround);
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < n; i++) {
      const v = Math.fround(rgb[i * 3 + c] / 255);
      x[c * n + i] = Math.fround(Math.fround(v - m[c]) / s[c]);
    }
  }
  return x;
}
