// Auto-rig worker: runs every detector on an image in the browser (onnxruntime-web) and returns a
// depth map, a character mask and detections (head, face, eyes, body parts, face landmarks, pose)
// for index.html to build its rig from. Runs as a module worker.
//
// Models are downloaded from Hugging Face on first use (pinned revisions, size + SHA-256 checked)
// and kept in the browser's Cache Storage, so later runs work offline. A local copy in models/
// next to this file is used instead when present (offline installs, tests).
//
// Requests (each with an `id`):
//   { type: 'run', id, bitmap: ImageBitmap (EXIF-corrected), name, backend: 'wasm'|'webgpu' }
//   { type: 'modelStatus', id }   -> { missingBytes, totalBytes, cached, local, count }
//   { type: 'download', id }      -> fetch every missing model now
//   { type: 'clearModels', id }   -> delete downloaded models
// Replies: { type: 'progress', id, step, index, total } (detection steps)
//          { type: 'download', id, loaded, total, file } (model download bytes)
//          { type: 'done', id, ...result } or { type: 'error', id, message }

import * as ort from './vendor/onnxruntime-web/ort.webgpu.min.mjs';

ort.env.wasm.wasmPaths = new URL('./vendor/onnxruntime-web/', import.meta.url).href;
// Threads need cross-origin isolation (tools/serve.mjs sends the headers); otherwise use one.
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 4) : 1;
ort.env.logLevel = 'error';

const SESSION_OPTS = { graphOptimizationLevel: 'all', logSeverityLevel: 3 };
const LOCAL_MODEL_DIR = new URL('./models/', import.meta.url).href;
const MODEL_CACHE = 'dynamic-avatar-models-v1';
const hf = (repo, rev, path) => `https://huggingface.co/${repo}/resolve/${rev}/${path}`;
const MODELS = {
  'head.onnx': { url: hf('deepghs/anime_head_detection', '06604feee81983792a57c21081e539c0ae229833', 'head_detect_v2.0_s/model.onnx'),
    size: 44585386, sha256: '6679f9b71192298bbf174d82e9e5581c3237b0c3dc67deace7cdbf686b070a00' },
  'face.onnx': { url: hf('deepghs/anime_face_detection', '784dc4c0bb692351ddcdbe6131a050b17d3025d5', 'face_detect_v1.4_s/model.onnx'),
    size: 44583229, sha256: '403b5bc93b6ff789b7d183418df4a1364049bac00c24acd927604a7ff6891483' },
  'eye.onnx': { url: hf('deepghs/anime_eye_detection', 'ba69e3ee3b0b23e7c948994e182f06cd46e534f1', 'eye_detect_v1.0_s/model.onnx'),
    size: 44583228, sha256: '7c5f0259103cc407e2a0f0b047a51271246b9525d27920315295a54367c5c583' },
  'booru.onnx': { url: hf('deepghs/booru_yolo', '0b38996f5c4dd9c391596c5d5579f44b1b8bc083', 'yolov8s_aa11/model.onnx'),
    size: 44610636, sha256: 'c98f041060ff55ba03b67612c44b9e2867e8056a0c26ae170b8fb14dfa0b2ac3' },
  // ailia-models' ONNX export of hysts/anime-face-detector (MIT), re-hosted because the original has no CORS.
  'landmarks.onnx': { url: hf('RoBorg/anime-face-hrnetv2-onnx', 'ea96bf499bcf3a56e8a2531d83debd3cc7be68b0', 'anime-face_hrnetv2.onnx'),
    size: 38601913, sha256: 'bfee98eefbff86838e58b753849766498e77a0abf47cb6a6619620e2ed4137fb' },
  'isnetis.onnx': { url: hf('skytnt/anime-seg', '493cb60893f47441b26ec4fb9a306bce9e342982', 'isnetis.onnx'),
    size: 176069933, sha256: 'f15622d853e8260172812b657053460e20806f04b9e05147d49af7bed31a6e99' },
  'dwpose.onnx': { url: hf('yzd-v/DWPose', '1a7144101628d69ee7a3768d1ee3a094070dc388', 'dw-ll_ucoco_384.onnx'),
    size: 134399116, sha256: '724f4ff2439ed61afb86fb8a1951ec39c6220682803b4a8bd4f598cd913b1843' },
  'depth.onnx': { url: hf('onnx-community/depth-anything-v2-small', '4472b7362082ad9968fee890ca0f1e5aca36b93d', 'onnx/model.onnx'),
    size: 99060839, sha256: 'afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c' },
};
const PROC_MAX = 1600;      // longest side used for detection
const DEPTH_SIDE = 728;     // Depth Anything input, multiple of 14
const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];
const BOORU_LABELS = ['head', 'bust', 'boob', 'shld', 'sideb', 'belly', 'nopan', 'butt', 'ass', 'split', 'sprd',
  'vsplt', 'vsprd', 'hip', 'wing', 'feral', 'hdrago', 'hpony', 'hfox', 'hrabb', 'hcat', 'hbear', 'jacko', 'jackx',
  'hhorse', 'hbird'];

// ---------------------------------------------------------------------------
// Model files: browser cache -> local models/ -> Hugging Face (then cached)
// ---------------------------------------------------------------------------
const localAvailable = new Map();   // file -> bool, checked once per worker
let localDir = null;                 // null = unknown; false once a probe 404s (one console error, not eight)

async function hasLocal(file) {
  if (localDir === false) return false;
  if (!localAvailable.has(file)) {
    let ok = false;
    try {
      const r = await fetch(LOCAL_MODEL_DIR + file, { method: 'HEAD' });
      ok = r.ok && +r.headers.get('content-length') === MODELS[file].size;
    } catch { /* not served */ }
    localAvailable.set(file, ok);
    if (localDir === null) localDir = ok;
  }
  return localAvailable.get(file);
}

async function isCached(file) {
  const cache = await caches.open(MODEL_CACHE);
  return !!(await cache.match(MODELS[file].url));
}

async function sha256Hex(buf) {
  const h = new Uint8Array(await crypto.subtle.digest('SHA-256', buf));
  return [...h].map((b) => b.toString(16).padStart(2, '0')).join('');
}

// Download one model with byte progress, verify it, and store it in the cache.
async function downloadModel(file, onBytes) {
  const m = MODELS[file];
  let res;
  try {
    res = await fetch(m.url);
  } catch (e) {
    throw new Error(`could not download ${file} (offline?)`);
  }
  if (!res.ok) throw new Error(`could not download ${file}: HTTP ${res.status}`);
  const buf = new Uint8Array(m.size);
  const reader = res.body.getReader();
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (n + value.length > m.size) throw new Error(`${file}: larger than expected`);
    buf.set(value, n);
    n += value.length;
    onBytes(value.length);
  }
  if (n !== m.size) throw new Error(`${file}: download incomplete (${n} of ${m.size} bytes)`);
  if (await sha256Hex(buf) !== m.sha256) throw new Error(`${file}: checksum mismatch`);
  const cache = await caches.open(MODEL_CACHE);
  await cache.put(m.url, new Response(buf, { headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': String(m.size) } }));
  return buf.buffer;
}

async function modelStatus() {
  let missingBytes = 0, totalBytes = 0, cached = 0, local = 0;
  const files = Object.keys(MODELS);
  for (const f of files) {
    totalBytes += MODELS[f].size;
    if (await isCached(f)) cached++;
    else if (await hasLocal(f)) local++;
    else missingBytes += MODELS[f].size;
  }
  return { missingBytes, totalBytes, cached, local, count: files.length };
}

// Download every model that is neither cached nor available locally, reporting total progress.
async function ensureModels(onProgress) {
  const missing = [];
  for (const f of Object.keys(MODELS)) if (!(await isCached(f)) && !(await hasLocal(f))) missing.push(f);
  const total = missing.reduce((a, f) => a + MODELS[f].size, 0);
  let loaded = 0;
  for (const f of missing) {
    onProgress({ loaded, total, file: f });
    await downloadModel(f, (b) => {
      loaded += b;
      onProgress({ loaded, total, file: f });
    });
  }
}

// Progress callback for ensureModels that posts at most ~10 updates a second.
function postDownloadProgress(id) {
  let last = 0;
  return (p) => {
    const now = performance.now();
    if (now - last < 100 && p.loaded < p.total) return;
    last = now;
    self.postMessage({ type: 'download', id, ...p });
  };
}

async function loadModel(file) {
  const cache = await caches.open(MODEL_CACHE);
  const hit = await cache.match(MODELS[file].url);
  if (hit) return hit.arrayBuffer();
  if (await hasLocal(file)) return (await fetch(LOCAL_MODEL_DIR + file)).arrayBuffer();
  return downloadModel(file, () => {});
}

// ---------------------------------------------------------------------------
// Sessions
// ---------------------------------------------------------------------------
let webgpuOk = null;   // null = untested

async function hasWebGPU() {
  if (webgpuOk === null) {
    try { webgpuOk = !!(self.navigator.gpu && await navigator.gpu.requestAdapter()); } catch { webgpuOk = false; }
  }
  return webgpuOk;
}

// backend: 'webgpu' (experimental; falls back to WASM per model if a model fails to load) or 'wasm'.
async function withSession(file, backend, fn) {
  const buf = await loadModel(file);
  let session = null, used = 'wasm';
  if (backend === 'webgpu' && await hasWebGPU()) {
    try {
      session = await ort.InferenceSession.create(buf, { ...SESSION_OPTS, executionProviders: ['webgpu'] });
      used = 'webgpu';
    } catch (e) {
      console.warn(`${file}: WebGPU failed, using WASM`, e);
    }
  } else if (backend === 'webgpu') {
    console.warn('WebGPU is not available in this browser; using WASM');
  }
  if (!session) session = await ort.InferenceSession.create(buf, { ...SESSION_OPTS, executionProviders: ['wasm'] });
  try {
    return await fn(session, used);
  } finally {
    await session.release();
  }
}

// ---------------------------------------------------------------------------
// Image helpers
// ---------------------------------------------------------------------------
function canvas2d(w, h) {
  const c = new OffscreenCanvas(w, h);
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  return { c, ctx };
}

// Draw `src` (sx, sy, sw, sh) into a w×h black canvas and return its RGBA pixels. Source areas
// outside the image stay black, like cv2.warpAffine with a zero border.
function crop(src, sx, sy, sw, sh, w, h) {
  const { ctx } = canvas2d(w, h);
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(src, sx, sy, sw, sh, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h).data;
}

// RGBA bytes -> planar float32 [1, 3, h, w]: (v * scale - mean) / std.
function toTensor(rgba, w, h, { scale = 1 / 255, mean = [0, 0, 0], std = [1, 1, 1] } = {}) {
  const n = w * h, out = new Float32Array(3 * n);
  for (let c = 0; c < 3; c++) {
    const m = mean[c], s = std[c];
    for (let i = 0; i < n; i++) out[c * n + i] = (rgba[i * 4 + c] * scale - m) / s;
  }
  return new ort.Tensor('float32', out, [1, 3, h, w]);
}

// Bilinear resize of a single-channel float image (OpenCV pixel-centre convention).
function resizeFloat(src, sw, sh, dw, dh) {
  const out = new Float32Array(dw * dh), fx = sw / dw, fy = sh / dh;
  for (let y = 0; y < dh; y++) {
    const yy = Math.min(sh - 1, Math.max(0, (y + 0.5) * fy - 0.5));
    const y0 = Math.floor(yy), y1 = Math.min(sh - 1, y0 + 1), ty = yy - y0;
    for (let x = 0; x < dw; x++) {
      const xx = Math.min(sw - 1, Math.max(0, (x + 0.5) * fx - 0.5));
      const x0 = Math.floor(xx), x1 = Math.min(sw - 1, x0 + 1), tx = xx - x0;
      const a = src[y0 * sw + x0] + (src[y0 * sw + x1] - src[y0 * sw + x0]) * tx;
      const b = src[y1 * sw + x0] + (src[y1 * sw + x1] - src[y1 * sw + x0]) * tx;
      out[y * dw + x] = a + (b - a) * ty;
    }
  }
  return out;
}

async function grayPNG(values, w, h) {
  const { c, ctx } = canvas2d(w, h);
  const img = ctx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const v = Math.round(Math.min(1, Math.max(0, values[i])) * 255);
    img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v;
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return c.convertToBlob({ type: 'image/png' });
}

function percentile(arr, p) {
  const s = Float32Array.from(arr).sort();
  const k = (s.length - 1) * p / 100, f = Math.floor(k), c = Math.min(s.length - 1, f + 1);
  return s[f] + (s[c] - s[f]) * (k - f);
}

// ---------------------------------------------------------------------------
// Detectors (ports of the dghs-imgutils pre- and post-processing for each model)
// ---------------------------------------------------------------------------
function nms(boxes, scores, iouThr) {
  const order = scores.map((s, i) => i).sort((a, b) => scores[b] - scores[a]);
  const area = (b) => (b[2] - b[0] + 1) * (b[3] - b[1] + 1);
  const keep = [];
  const dead = new Uint8Array(order.length);
  for (let oi = 0; oi < order.length; oi++) {
    if (dead[oi]) continue;
    const i = order[oi], a = boxes[i];
    keep.push(i);
    for (let oj = oi + 1; oj < order.length; oj++) {
      if (dead[oj]) continue;
      const b = boxes[order[oj]];
      const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]) + 1);
      const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]) + 1);
      const inter = w * h;
      if (inter / (area(a) + area(b) - inter) > iouThr) dead[oj] = 1;
    }
  }
  return keep;
}

// YOLOv8 (imgutils yolo_predict): stretch to 640×640, output [1, 4 + classes, anchors].
async function yolo(session, small, sw, sh, { conf, iou, labels }) {
  const S = 640;
  const x = toTensor(crop(small, 0, 0, sw, sh, S, S), S, S);
  const out = (await session.run({ images: x })).output0;
  const [, rows, n] = out.dims, d = out.data, nc = rows - 4;
  const boxes = [], scores = [], classes = [];
  for (let i = 0; i < n; i++) {
    let best = -1, bc = 0;
    for (let c = 0; c < nc; c++) { const v = d[(4 + c) * n + i]; if (v > best) { best = v; bc = c; } }
    if (best <= conf) continue;
    const cx = d[i], cy = d[n + i], w = d[2 * n + i], h = d[3 * n + i];
    boxes.push([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]);
    scores.push(best);
    classes.push(bc);
  }
  const clip = (v, m) => Math.round(Math.min(m, Math.max(0, v)));
  return nms(boxes, scores, iou).map((i) => {
    const b = boxes[i];
    return [[clip(b[0] / S * sw, sw), clip(b[1] / S * sh, sh), clip(b[2] / S * sw, sw), clip(b[3] / S * sh, sh)],
      labels[classes[i]], scores[i]];
  });
}

// Highest-scoring detection, preferring ones overlapping `near`.
function best(dets, near) {
  if (!dets.length) return null;
  const ov = (b) => {
    if (!near) return 1;
    const ix = Math.max(0, Math.min(b[2], near[2]) - Math.max(b[0], near[0]));
    const iy = Math.max(0, Math.min(b[3], near[3]) - Math.max(b[1], near[1]));
    return ix * iy / ((b[2] - b[0]) * (b[3] - b[1]) + 1e-6);
  };
  const key = (d) => [ov(d[0]) > 0.5 ? 1 : 0, d[2] * ((d[0][2] - d[0][0]) * (d[0][3] - d[0][1])) ** 0.25];
  return dets.reduce((a, b) => {
    const ka = key(a), kb = key(b);
    return kb[0] > ka[0] || (kb[0] === ka[0] && kb[1] > ka[1]) ? b : a;
  });
}

// 28-point anime face landmarks (hysts HRNetV2) from a square crop around the face box.
async function landmarks(session, small, box) {
  const [x0, y0, x1, y1] = box;
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, s = Math.max(x1 - x0, y1 - y0) * 1.25;
  const x = toTensor(crop(small, cx - s / 2, cy - s / 2, s, s, 256, 256), 256, 256,
    { mean: IMAGENET_MEAN, std: IMAGENET_STD });
  const hm = (await session.run({ img: x })).heatmap;
  const [, k, hh, hw] = hm.dims, d = hm.data, pts = [];
  for (let j = 0; j < k; j++) {
    let bi = 0, bv = -Infinity;
    for (let i = 0; i < hh * hw; i++) { const v = d[j * hh * hw + i]; if (v > bv) { bv = v; bi = i; } }
    const py = Math.floor(bi / hw), px = bi % hw;
    pts.push([(px + 0.5) / hw * s + cx - s / 2, (py + 0.5) / hh * s + cy - s / 2, bv]);
  }
  return pts;
}

// DWPose whole-body keypoints (imgutils dwpose_estimate) for one person box, reordered so the
// first 18 points are OpenPose-18 body points.
async function dwpose(session, small, box) {
  const W = 288, H = 384;
  const cx = (box[0] + box[2]) / 2, cy = (box[1] + box[3]) / 2;
  let sw = (box[2] - box[0]) * 1.25, sh = (box[3] - box[1]) * 1.25;
  if (sw > sh * W / H) sh = sw * H / W; else sw = sh * W / H;
  const x = toTensor(crop(small, cx - sw / 2, cy - sh / 2, sw, sh, W, H), W, H,
    { scale: 1, mean: [123.675, 116.28, 103.53], std: [58.395, 57.12, 57.375] });
  const out = await session.run({ input: x });
  const sx = out.simcc_x, sy = out.simcc_y;
  const k = sx.dims[1], nx = sx.dims[2], ny = sy.dims[2];
  let kp = [];
  for (let j = 0; j < k; j++) {
    let bx = 0, vx = -Infinity, by = 0, vy = -Infinity;
    for (let i = 0; i < nx; i++) { const v = sx.data[j * nx + i]; if (v > vx) { vx = v; bx = i; } }
    for (let i = 0; i < ny; i++) { const v = sy.data[j * ny + i]; if (v > vy) { vy = v; by = i; } }
    const val = Math.min(vx, vy);
    const lx = val <= 0 ? -1 : bx, ly = val <= 0 ? -1 : by;
    kp.push([lx / 2 / W * sw + cx - sw / 2, ly / 2 / H * sh + cy - sh / 2, val]);
  }
  // Insert a neck (mean of the shoulders) at 17, then move body points to OpenPose order.
  const neck = [(kp[5][0] + kp[6][0]) / 2, (kp[5][1] + kp[6][1]) / 2, kp[5][2] > 0.3 && kp[6][2] > 0.3 ? 1 : 0];
  kp.splice(17, 0, neck);
  const mm = [17, 6, 8, 10, 7, 9, 12, 14, 16, 13, 15, 2, 1, 4, 3];
  const op = [1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17];
  const src = kp.map((p) => p.slice());
  op.forEach((o, i) => { kp[o] = src[mm[i]]; });
  return kp;
}

// skytnt anime-seg ISNet: 1024 letterbox, output alpha. Returns a float mask at sw×sh.
async function segment(session, small, sw, sh) {
  const S = 1024;
  const [h, w] = sh > sw ? [S, Math.trunc(S * sw / sh)] : [Math.trunc(S * sh / sw), S];
  const ph = S - h, pw = S - w, oy = Math.floor(ph / 2), ox = Math.floor(pw / 2);
  const { ctx } = canvas2d(S, S);
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, S, S);
  ctx.drawImage(small, 0, 0, sw, sh, ox, oy, w, h);
  const x = toTensor(ctx.getImageData(0, 0, S, S).data, S, S);
  const m = (await session.run({ img: x })).mask.data;
  const cropM = new Float32Array(w * h);
  for (let y = 0; y < h; y++) cropM.set(m.subarray((y + oy) * S + ox, (y + oy) * S + ox + w), y * w);
  return resizeFloat(cropM, w, h, sw, sh);
}

// Keep only mask components that overlap the character box (drops stray background blobs).
function cleanMask(mask, w, h, keepBox) {
  const lab = new Int32Array(w * h);
  const areas = [0], inside = [0];
  const [bx0, by0, bx1, by1] = keepBox.map(Math.trunc);
  const stack = new Int32Array(w * h);
  let n = 0;
  for (let i = 0; i < w * h; i++) {
    if (mask[i] <= 0.5 || lab[i]) continue;
    n++;
    let sp = 0, area = 0, ins = 0;
    stack[sp++] = i;
    lab[i] = n;
    while (sp) {
      const p = stack[--sp], px = p % w, py = (p - px) / w;
      area++;
      if (px >= bx0 && px < bx1 && py >= by0 && py < by1) ins++;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = py + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = px + dx;
          if (xx < 0 || xx >= w) continue;
          const q = yy * w + xx;
          if (!lab[q] && mask[q] > 0.5) { lab[q] = n; stack[sp++] = q; }
        }
      }
    }
    areas.push(area);
    inside.push(ins);
  }
  if (n <= 1) return mask;
  let biggest = 1;
  for (let i = 2; i <= n; i++) if (areas[i] > areas[biggest]) biggest = i;
  const keepLab = areas.map((a, i) => i > 0 && (i === biggest || inside[i] > 0.3 * a));
  // keep = dilate(components, 9×9), done as two separable max passes.
  const k1 = new Uint8Array(w * h), k2 = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) k1[i] = keepLab[lab[i]] ? 1 : 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let v = 0;
    for (let d = -4; d <= 4 && !v; d++) { const xx = x + d; if (xx >= 0 && xx < w) v = k1[y * w + xx]; }
    k2[y * w + x] = v;
  }
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let v = 0;
    for (let d = -4; d <= 4 && !v; d++) { const yy = y + d; if (yy >= 0 && yy < h) v = k2[yy * w + x]; }
    out[y * w + x] = v ? mask[y * w + x] : 0;
  }
  return out;
}

// Depth Anything V2: relative depth, 0 = far, 1 = near, at sw×sh.
async function depthMap(session, small, sw, sh) {
  const sc = DEPTH_SIDE / Math.max(sw, sh);
  const nh = Math.max(14, Math.round(sh * sc / 14) * 14), nw = Math.max(14, Math.round(sw * sc / 14) * 14);
  const x = toTensor(crop(small, 0, 0, sw, sh, nw, nh), nw, nh, { mean: IMAGENET_MEAN, std: IMAGENET_STD });
  const out = (await session.run({ pixel_values: x })).predicted_depth;
  const [, oh, ow] = out.dims, d = out.data;
  const lo = percentile(d, 0.5), hi = percentile(d, 99.5);
  const norm = new Float32Array(d.length);
  for (let i = 0; i < d.length; i++) norm[i] = Math.min(1, Math.max(0, (d[i] - lo) / (hi - lo + 1e-6)));
  return resizeFloat(norm, ow, oh, sw, sh);
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------
async function run({ id, bitmap, name, backend }) {
  // Fetch any missing models first so the download shows as one progress bar.
  await ensureModels(postDownloadProgress(id));

  const W = bitmap.width, H = bitmap.height;
  const sc = Math.min(1, PROC_MAX / Math.max(W, H));
  const sw = Math.max(1, Math.round(W * sc)), sh = Math.max(1, Math.round(H * sc));
  const { c: small, ctx } = canvas2d(sw, sh);
  ctx.drawImage(bitmap, 0, 0, sw, sh);
  bitmap.close();

  const steps = ['head', 'face', 'eyes', 'body parts', 'landmarks', 'segmentation', 'pose', 'depth'];
  const timings = {}, used = new Set();
  let stepIndex = 0;
  const step = async (label, file, fn, be = backend) => {
    self.postMessage({ type: 'progress', id, step: label, index: stepIndex++, total: steps.length });
    const t = performance.now();
    const r = await withSession(file, be, (s, ep) => { used.add(ep); return fn(s); });
    timings[label] = Math.round(performance.now() - t);
    return r;
  };

  const heads = await step('head', 'head.onnx', (s) => yolo(s, small, sw, sh, { conf: 0.4, iou: 0.7, labels: ['head'] }));
  const head = best(heads);
  const faces = await step('face', 'face.onnx', (s) => yolo(s, small, sw, sh, { conf: 0.25, iou: 0.7, labels: ['face'] }));
  const face = best(faces, head ? head[0] : null);
  const eyes = await step('eyes', 'eye.onnx', (s) => yolo(s, small, sw, sh, { conf: 0.3, iou: 0.3, labels: ['eye'] }));
  const booru = await step('body parts', 'booru.onnx', (s) => yolo(s, small, sw, sh, { conf: 0.25, iou: 0.7, labels: BOORU_LABELS }));
  let lms = null;
  const withLandmarks = () => step('landmarks', 'landmarks.onnx', (s) => landmarks(s, small, face[0]), 'wasm');
  // Landmarks always on WASM: the HRNet heatmaps drift on WebGPU (eyebrow confidences drop).
  if (face) lms = await withLandmarks();
  else stepIndex++;

  let mask = await step('segmentation', 'isnetis.onnx', (s) => segment(s, small, sw, sh));
  const boxes = (head ? [head] : []).concat(booru).map((d) => d[0]);
  if (boxes.length) {
    const kb = [Math.min(...boxes.map((b) => b[0])), Math.min(...boxes.map((b) => b[1])),
      Math.max(...boxes.map((b) => b[2])), Math.max(...boxes.map((b) => b[3]))];
    mask = cleanMask(mask, sw, sh, kb);
  }

  // Person box for the pose model: the character mask's extent (instead of a separate person detector).
  let px0 = sw, py0 = sh, px1 = -1, py1 = -1;
  for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
    if (mask[y * sw + x] > 0.5) { if (x < px0) px0 = x; if (x > px1) px1 = x; if (y < py0) py0 = y; if (y > py1) py1 = y; }
  }
  const personBox = px1 < 0 ? [0, 0, sw, sh] : [px0, py0, px1 + 1, py1 + 1];
  const pose = await step('pose', 'dwpose.onnx', (s) => dwpose(s, small, personBox));
  const depth = await step('depth', 'depth.onnx', (s) => depthMap(s, small, sw, sh));

  const nb = (b) => [b[0] / sw, b[1] / sh, b[2] / sw, b[3] / sh];
  const detect = {
    image: name,
    width: W, height: H,
    head: head ? { box: nb(head[0]), score: head[2] } : null,
    face: face ? { box: nb(face[0]), score: face[2] } : null,
    eyes: eyes.map(([b, , s]) => ({ box: nb(b), score: s })),
    parts: booru.map(([b, l, s]) => ({ label: l, box: nb(b), score: s })),
    faceLandmarks: lms ? lms.map(([x, y, c]) => [x / sw, y / sh, c]) : null,
    pose: pose.map(([x, y, c]) => [x / sw, y / sh, c]),
    personBox: nb(personBox),
    source: 'browser',
  };
  const [depthBlob, maskBlob] = await Promise.all([grayPNG(depth, sw, sh), grayPNG(mask, sw, sh)]);
  return { detect, depthBlob, maskBlob, timings, backend: [...used].join('+') };
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    let r;
    if (msg.type === 'run') r = await run(msg);
    else if (msg.type === 'modelStatus') r = await modelStatus();
    else if (msg.type === 'download') {
      await ensureModels(postDownloadProgress(msg.id));
      r = await modelStatus();
    } else if (msg.type === 'clearModels') {
      await caches.delete(MODEL_CACHE);
      r = await modelStatus();
    } else return;
    self.postMessage({ type: 'done', id: msg.id, ...r });
  } catch (err) {
    self.postMessage({ type: 'error', id: msg.id, message: err && err.message ? err.message : String(err) });
  }
};
