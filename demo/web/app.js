// The page: takes a photo, has worker.js run the model on it, and shows the estimate, the 80% range, the confidence
// and a chart. The numbers follow src/flickrfocal/estimate.py and focal_dist.py; the text and chart follow demo/app.py.
const $ = (id) => document.getElementById(id);
const cfg = await (await fetch("config.json", { cache: "no-cache" })).json();
const version = new URL(import.meta.url).search;  // "?v=..." (scripts/22_publish_hf.py), so files from one release go together

const RANGES = [  // focal.py FOCAL_BUCKETS: [lo, hi) in 35mm-equivalent mm
  ["Ultra-wide", "Ultra-wide (<24mm)", 0, 24], ["Wide", "Wide (24-34mm)", 24, 35],
  ["Standard", "Standard (35-69mm)", 35, 70], ["Short tele", "Short tele (70-134mm)", 70, 135],
  ["Telephoto", "Telephoto (135-299mm)", 135, 300], ["Super-tele", "Super-tele (300mm+)", 300, Infinity],
];
const CONFIDENCE = ["confident", "moderately sure", "unsure"];
const STANDARD_ASPECTS = [1, 4 / 3, 3 / 2, 16 / 9, 5 / 4, 7 / 5];
const C = cfg.bin_centers_log2;

// --- estimate.py / focal_dist.py --------------------------------------------------------------------------------------
function rangeIndex(mm) { let i = 0; for (const r of RANGES.slice(1)) if (mm >= r[2]) i++; return i; }

function quantileLog2(p, q) {  // each bin's mass spread evenly over its width
  const n = p.length, h = C[1] - C[0];
  const cdf = new Float64Array(n);
  let s = 0, j = 0;
  for (let i = 0; i < n; i++) { s += p[i]; cdf[i] = s; if (cdf[i] < q) j++; }
  j = Math.min(j, n - 1);
  const prev = j > 0 ? cdf[j - 1] : 0;
  const pos = Math.min(Math.max((q - prev) / Math.max(p[j], 1e-12), 0), 1);
  return C[j] - h / 2 + pos * h;
}

function soften(p, t) {
  const z = Array.from(p, (v) => Math.log(Math.min(Math.max(v, 1e-12), 1)) / t);
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

function sixRanges(p) { const six = [0, 0, 0, 0, 0, 0]; p.forEach((v, i) => { six[rangeIndex(2 ** C[i])] += v; }); return six; }

function estimate(probs) {
  const raw = Array.from(probs, Number);
  const cal = soften(raw, cfg.temperature);
  const e = {
    mm: 2 ** quantileLog2(raw, 0.5), lo: 2 ** quantileLog2(cal, 0.1), hi: 2 ** quantileLog2(cal, 0.9),
    probs: cal, six: sixRanges(cal),
  };
  const width = Math.log2(2 ** quantileLog2(raw, 0.9) / 2 ** quantileLog2(raw, 0.1));
  const k = width <= cfg.width_cuts[0] ? 0 : width <= cfg.width_cuts[1] ? 1 : 2;
  e.confidence = CONFIDENCE[k];
  e.typicalError = cfg.conf_error_pct[k];
  return e;
}

const errorPct = (a, b) => (2 ** Math.abs(Math.log2(a / b)) - 1) * 100;
const isStandardAspect = (w, h) => STANDARD_ASPECTS.some((a) => Math.abs(Math.max(w, h) / Math.min(w, h) / a - 1) <= 0.015);

// Python's "{:.0f}" and "{:.0%}": halves go to the even neighbour.
function r0(v) { const f = Math.floor(v), d = v - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1); }
const pct = (p) => `${r0(p * 100)}%`;

// --- EXIF focal length (JPEG only), as estimate.exif_focal ----------------------------------------------------------
function exifFocal(buf) {
  const v = new DataView(buf);
  if (v.byteLength < 4 || v.getUint16(0) !== 0xffd8) return {};
  let o = 2;
  while (o + 4 <= v.byteLength) {
    const marker = v.getUint16(o), len = v.getUint16(o + 2);
    if ((marker & 0xff00) !== 0xff00 || marker === 0xffda) break;
    if (marker === 0xffe1 && o + 10 <= v.byteLength && v.getUint32(o + 4) === 0x45786966) return readTiff(v, o + 10, o + 2 + len);
    o += 2 + len;
  }
  return {};
}

function readTiff(v, t, end) {
  if (end > v.byteLength) end = v.byteLength;
  const le = v.getUint16(t) === 0x4949;
  const u16 = (p) => v.getUint16(p, le), u32 = (p) => v.getUint32(p, le);
  const entries = (ifd) => {
    const out = {};
    if (ifd + 2 > end) return out;
    const n = u16(ifd);
    for (let i = 0; i < n; i++) {
      const e = ifd + 2 + i * 12;
      if (e + 12 > end) break;
      out[u16(e)] = { type: u16(e + 2), at: e + 8 };
    }
    return out;
  };
  const ifd0 = entries(t + u32(t + 4));
  if (!ifd0[0x8769]) return {};
  const ex = entries(t + u32(ifd0[0x8769].at));
  const mm = (tag) => {
    const e = ex[tag];
    if (!e) return null;
    let val = null;
    const p = e.type === 5 || e.type === 10 || e.type === 12 ? t + u32(e.at) : e.at;  // 8-byte values are stored elsewhere
    if (p + 8 > end && p !== e.at) return null;
    if (e.type === 5) { const d = u32(p + 4); val = d ? u32(p) / d : null; }                       // camera files: a fraction
    else if (e.type === 10) { const d = v.getInt32(p + 4, le); val = d ? v.getInt32(p, le) / d : null; }
    else if (e.type === 12) val = v.getFloat64(p, le);
    else if (e.type === 11) val = v.getFloat32(p, le);
    else if (e.type === 3) val = u16(p);
    else if (e.type === 4) val = u32(p);
    return Number.isFinite(val) && val > 0 ? val : null;
  };
  return { f: mm(0x920a), f35: mm(0xa405) };
}

// --- chart: the same layout as demo/app.py's matplotlib chart ------------------------------------------------------
const INK = "#0b0b0b", INK_2 = "#52514e", MUTED = "#898781", GRID = "#e1e0d9";
const IN_RANGE = "#2a78d6", OUT_RANGE = "#cde2fb";
const TICKS = [14, 24, 35, 50, 85, 135, 200, 400, 800];

// Drawn at the width it is shown at (up to 640 px), so the text stays readable on a phone.
function chart(e, cameraMm, width) {
  const W = Math.round(Math.max(320, Math.min(640, width || 640))), H = 270, L = 14, R = 14, T = 10, B = 52;
  const x = (mm) => L + (Math.log2(mm) - 3) / (Math.log2(2000) - 3) * (W - L - R);
  const top = Math.max(...e.probs) * 1.32;
  const y = (p) => H - B - (p / top) * (H - T - B);
  const h = C[1] - C[0];
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Chart of how likely each focal length is">`;
  for (const r of RANGES.slice(1)) s += `<line x1="${x(r[2])}" x2="${x(r[2])}" y1="${T}" y2="${H - B}" stroke="${GRID}" stroke-width="0.8"/>`;
  e.probs.forEach((p, i) => {
    const a = x(2 ** (C[i] - h / 2)), b = x(2 ** (C[i] + h / 2)), mid = 2 ** C[i];
    const fill = mid >= e.lo && mid <= e.hi ? IN_RANGE : OUT_RANGE;
    s += `<rect x="${a}" y="${y(p)}" width="${b - a + 0.4}" height="${H - B - y(p)}" fill="${fill}"/>`;
  });
  const edges = [8, 24, 35, 70, 135, 300, 2000];
  if (W >= 520) {  // narrower, the names would overlap; the range bars under the chart name them
    RANGES.forEach((r, i) => {
      s += `<text x="${x(Math.sqrt(edges[i] * edges[i + 1]))}" y="${y(top * 0.97) + 9}" text-anchor="middle" font-size="11" fill="${MUTED}">${r[0]}</text>`;
    });
  }
  const mark = (mm, text, at, color, width, dash) => {
    const right = mm < 400, xx = x(mm);
    s += `<line x1="${xx}" x2="${xx}" y1="${y(0)}" y2="${y(top * 0.88)}" stroke="${color}" stroke-width="${width}"${dash ? ' stroke-dasharray="4 2.6"' : ""}/>`;
    s += `<text x="${x(mm * (right ? 1.04 : 0.96))}" y="${y(top * at) + 10}" text-anchor="${right ? "start" : "end"}" font-size="11.5" fill="${color}">${text}</text>`;
  };
  mark(e.mm, `estimate ${r0(e.mm)} mm`, 0.88, INK, 1.6);
  if (cameraMm) mark(cameraMm, `camera ${r0(cameraMm)} mm`, 0.76, INK_2, 1.4, true);
  s += `<line x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}" stroke="${INK_2}" stroke-width="0.8"/>`;
  for (const t of TICKS) {
    s += `<line x1="${x(t)}" x2="${x(t)}" y1="${H - B}" y2="${H - B + 4}" stroke="${INK_2}" stroke-width="0.8"/>`;
    s += `<text x="${x(t)}" y="${H - B + 17}" text-anchor="middle" font-size="11.5" fill="${INK_2}">${t}</text>`;
  }
  s += `<text x="${W / 2}" y="${H - 8}" text-anchor="middle" font-size="12" fill="${INK}">Focal length, 35mm-equivalent (mm)</text>`;
  return s + "</svg>";
}

// --- text: demo/app.py summary() -----------------------------------------------------------------------------------
function summary(e, exif, w, h) {
  const j = e.six.indexOf(Math.max(...e.six));
  const out = [`<h2>About ${r0(e.mm)} mm</h2>`,
    `<p>35mm-equivalent. <b>80% range: ${r0(e.lo)} to ${r0(e.hi)} mm.</b> Most likely range: ${RANGES[j][1]}, ${pct(e.six[j])} chance.</p>`,
    `<p><b>${e.confidence[0].toUpperCase() + e.confidence.slice(1)}.</b> On validation photos where the model was this sure, it was typically ${r0(e.typicalError)}% off.</p>`];
  if (exif.f35) {
    const where = e.lo <= exif.f35 && exif.f35 <= e.hi ? "inside" : "outside";
    out.push(`<p>Your camera recorded <b>${r0(exif.f35)} mm</b> (35mm-equivalent): the estimate is ${r0(errorPct(e.mm, exif.f35))}% off, and the camera's value is ${where} the 80% range.</p>`);
  } else if (exif.f) {
    out.push(`<p>Your camera recorded ${exif.f.toFixed(1)} mm but not the 35mm-equivalent, which depends on the sensor size, so the two can't be compared directly.</p>`);
  }
  if (!isStandardAspect(w, h)) {
    out.push("<p><i>This photo's shape doesn't match a camera sensor's, so it may be cropped. A cropped photo looks longer than the focal length the camera recorded.</i></p>");
  }
  return out.join("");
}

function rangeBars(six) {
  const j = six.indexOf(Math.max(...six));
  return `<div class="small">Chance of each range</div>` + RANGES.map((r, i) =>
    `<div class="rb${i === j ? " top" : ""}"><span class="name">${r[1]}</span><span class="bar"><span style="width:${(six[i] * 100).toFixed(1)}%"></span></span><span class="p">${pct(six[i])}</span></div>`).join("");
}

// --- the model, in a background thread -----------------------------------------------------------------------------
// On this computer only, ?model=... tries a local copy of the model and ?backend=wasm skips the graphics card.
const local = ["localhost", "127.0.0.1"].includes(location.hostname);
const query = new URLSearchParams(location.search);
const modelUrl = (local && query.get("model")) || cfg.model_url;
let backend = null;
const status = $("status");
const worker = new Worker(new URL(`worker.js${version}`, import.meta.url), { type: "module" });
let ready = false, pending = null, nextId = 1;
const waiting = new Map();
const MB = (b) => (b / 1e6).toFixed(0);

worker.onmessage = ({ data: m }) => {
  if (m.type === "progress") {
    status.textContent = m.cached ? "Loading the model from your browser's cache…"
      : `Downloading the model, once: ${MB(m.got)} of ${MB(m.total)} MB`;
  } else if (m.type === "preparing") {
    status.textContent = "Preparing the model…";
  } else if (m.type === "ready") {
    ready = true;
    backend = m.backend;
    status.textContent = "Ready. Your photo stays on your device: the model runs in your browser"
      + (backend === "webgpu" ? ", on your graphics card." : " (on the processor, so each photo takes 10 seconds or more).");
    status.classList.add("ok");
    if (pending) { const p = pending; pending = null; analyse(p); }
  } else if (m.type === "result") {
    waiting.get(m.id)?.resolve(m);
    waiting.delete(m.id);
  } else if (m.type === "error") {
    if (m.id && waiting.has(m.id)) { waiting.get(m.id).reject(new Error(m.message)); waiting.delete(m.id); return; }
    status.textContent = `The model couldn't be loaded: ${m.message}. Reloading the page may help.`;
    status.classList.add("bad");
  }
};
worker.onerror = (ev) => {
  status.textContent = `This browser couldn't start the model (${ev.message || "the background thread failed"}). A recent Chrome, Edge, Firefox or Safari should work.`;
  status.classList.add("bad");
};
worker.postMessage({ type: "init", modelUrl, modelBytes: cfg.model_bytes, cacheName: `focal-model-${cfg.model_sha256.slice(0, 12)}`,
  size: cfg.img_size, mean: cfg.mean, std: cfg.std, fill: cfg.fill, backend: local ? query.get("backend") : null });

function runModel(bitmap, debug = false) {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    waiting.set(id, { resolve, reject });
    worker.postMessage({ type: "run", id, bitmap, debug }, [bitmap]);
  });
}

async function decode(blob) {
  const opts = { imageOrientation: "from-image", colorSpaceConversion: "none", premultiplyAlpha: "none" };
  try { return await createImageBitmap(blob, opts); } catch { return await createImageBitmap(blob); }
}

// The whole path from a file to the numbers, without touching the page (used by analyse() and by tests).
async function predict(blob, debug = false) {
  const head = await blob.slice(0, 256 * 1024).arrayBuffer();
  let exif = {};
  try { exif = exifFocal(head); } catch { exif = {}; }
  const bitmap = await decode(blob);
  const w = bitmap.width, h = bitmap.height;
  const r = await runModel(bitmap, debug);
  return { e: estimate(r.probs), probs: r.probs, exif, w, h, ms: r.ms, rgb: r.rgb };
}

// --- the page ------------------------------------------------------------------------------------------------------
const preview = $("preview"), hint = $("hint"), result = $("result");
let busy = 0;

function show(blob) {
  if (preview.src) URL.revokeObjectURL(preview.src);
  preview.src = URL.createObjectURL(blob);
  preview.hidden = false;
  hint.hidden = true;
  if (!ready) { pending = blob; result.innerHTML = `<p class="muted">The estimate will appear when the model has loaded.</p>`; return; }
  analyse(blob);
}

let shown = null, drawnAt = 0;  // the result on screen, and the width its chart was drawn at
function drawChart() {
  drawnAt = $("chart").clientWidth;
  $("chart").innerHTML = chart(shown.e, shown.exif.f35, drawnAt);
}
new ResizeObserver(() => { if (shown && Math.abs($("chart").clientWidth - drawnAt) > 20) drawChart(); }).observe($("chart"));

async function analyse(blob) {
  const mine = ++busy;
  shown = null;
  result.innerHTML = `<p class="muted"><span class="spinner"></span>Estimating…${backend === "webgpu" ? "" : " on the processor this takes 10 seconds or more."}</p>`;
  $("chart").innerHTML = ""; $("ranges").hidden = true; $("caption").hidden = true;
  try {
    const r = await predict(blob);
    if (mine !== busy) return;  // a newer photo was chosen meanwhile
    result.innerHTML = summary(r.e, r.exif, r.w, r.h);
    shown = r;
    drawChart();
    $("caption").hidden = false;
    $("ranges").innerHTML = rangeBars(r.e.six);
    $("ranges").hidden = false;
  } catch (err) {
    if (mine !== busy) return;
    const p = Object.assign(document.createElement("p"), { className: "bad",
      textContent: `This photo couldn't be read (${err.message}). JPEG, PNG and WebP files work.` });
    result.replaceChildren(p);
  }
}

$("file").addEventListener("change", (ev) => { const f = ev.target.files[0]; if (f) show(f); ev.target.value = ""; });
const drop = $("drop");
drop.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); $("file").click(); } });
for (const t of ["dragenter", "dragover"]) drop.addEventListener(t, (ev) => { ev.preventDefault(); drop.classList.add("over"); });
for (const t of ["dragleave", "drop"]) drop.addEventListener(t, () => drop.classList.remove("over"));
drop.addEventListener("drop", (ev) => {
  ev.preventDefault();
  const f = [...ev.dataTransfer.files].find((x) => x.type.startsWith("image/"));
  if (f) show(f);
});
document.addEventListener("paste", (ev) => {
  const f = [...(ev.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
  if (f) show(f);
});

for (const ex of cfg.examples) {
  const b = document.createElement("button");
  b.className = "thumb";
  b.title = ex.title;
  const img = Object.assign(document.createElement("img"), { src: ex.file, alt: ex.title, loading: "lazy" });
  b.append(img);
  b.addEventListener("click", async () => show(await (await fetch(ex.file)).blob()));
  $("examples").append(b);
}

const st = cfg.stats;
$("about").innerHTML = [
  `<p>The model is DINOv2 ViT-B, fine-tuned on ${cfg.n_train.toLocaleString("en")} Flickr photos whose licences allow sharing
  (CC BY, CC BY-SA and public domain). It sees the whole frame, padded to a square, and outputs a probability for each focal length.
  On ${st.test_photos.toLocaleString("en")} test photos by ${st.photographers.toLocaleString("en")} photographers it never saw, it was typically
  ${st.median_error_pct.toFixed(1)}% off, picked the right range ${pct(st.range_accuracy)} of the time, and its 80% range held the true value
  ${pct(st.interval_80_coverage)} of the time.</p>`,
  `<p>This page runs a compressed copy (8-bit weights, ${MB(cfg.model_bytes)} MB instead of 345 MB) with ONNX Runtime Web.
  ${cfg.browser_check}</p>`,
  `<p>It does worst on very long lenses and on photos that were cropped or digitally zoomed, which look longer than the focal length the camera recorded.</p>`,
  `<p>Your photo never leaves your device: the page downloads the model once, your browser keeps it, and the estimate is computed on your device.
  The model and the credits for the photographers whose work trained it: <a href="${cfg.model_page}">${cfg.model_page.replace("https://", "")}</a>.
  Code, report and how the model was trained: <a href="${cfg.github}">${cfg.github.replace("https://", "")}</a>.</p>`,
].join("");

// For checking the page against the Python version (scripts/22_publish_hf.py --check).
window.focal = { predict, estimate, exifFocal, backend: () => backend, whenReady: () => new Promise((res) => {
  const t = setInterval(() => { if (ready) { clearInterval(t); res(true); } }, 100);
}) };
