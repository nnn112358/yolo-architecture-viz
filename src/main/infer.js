/* ================= ブラウザ内推論（onnxruntime-web）: scripts/extract.py と同じ計算 ================= */
const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/";
let sessionP = null;

function loadScript(src) {
  return new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = src; s.onload = res; s.onerror = () => rej(new Error("onnxruntime-web を読み込めませんでした"));
    document.head.appendChild(s);
  });
}
function getSession() {
  sessionP ||= (async () => {
    if (!window.ort) await loadScript(ORT_URL + "ort.min.js");
    ort.env.wasm.wasmPaths = ORT_URL; ort.env.wasm.numThreads = 1;
    return ort.InferenceSession.create("yolo11n_viz.onnx", { executionProviders: ["wasm"] });
  })().catch(e => { sessionP = null; throw e; });
  return sessionP;
}
const setStatus = (t, err = false) => { const s = $("status"); s.textContent = t; s.title = t; s.classList.toggle("err", err); };
const nextFrame = () => new Promise(r => setTimeout(r, 30));

function letterbox(img) {
  const w = img.naturalWidth, h = img.naturalHeight, r = Math.min(640 / w, 640 / h);
  const nw = Math.round(w * r), nh = Math.round(h * r);
  const left = Math.round((640 - nw) / 2 - 0.1), top = Math.round((640 - nh) / 2 - 0.1);
  const c = document.createElement("canvas"); c.width = c.height = 640;
  const g = c.getContext("2d"); g.fillStyle = "rgb(114,114,114)"; g.fillRect(0, 0, 640, 640);
  g.imageSmoothingQuality = "high"; g.drawImage(img, left, top, nw, nh);
  const px = g.getImageData(0, 0, 640, 640).data, x = new Float32Array(3 * 640 * 640);
  for (let i = 0, n = 640 * 640; i < n; i++) { x[i] = px[i * 4] / 255; x[n + i] = px[i * 4 + 1] / 255; x[2 * n + i] = px[i * 4 + 2] / 255; }
  return { canvas: c, x };
}
function pct(sorted, q) {
  const p = q / 100 * (sorted.length - 1), i = Math.floor(p), f = p - i;
  return sorted[i] + ((sorted[Math.min(i + 1, sorted.length - 1)] - sorted[i]) * f);
}
function encodeGrayCanvas(im, W, H, maxside) {
  const c = document.createElement("canvas"); c.width = W; c.height = H;
  c.getContext("2d").putImageData(im, 0, 0);
  if (Math.max(H, W) <= maxside) return c.toDataURL("image/png");
  const d = document.createElement("canvas"); d.width = d.height = maxside;
  const dg = d.getContext("2d"); dg.imageSmoothingQuality = "high"; dg.drawImage(c, 0, 0, maxside, maxside);
  return d.toDataURL("image/png");
}
function grayURL(a, H, W, maxside) {
  const s = Float32Array.from(a).sort(), lo = pct(s, 1), hi = pct(s, 99.5), k = 255 / (hi - lo + 1e-6);
  const im = new ImageData(W, H);
  for (let i = 0; i < a.length; i++) {
    const v = Math.max(0, Math.min(255, (a[i] - lo) * k));
    im.data[i * 4] = im.data[i * 4 + 1] = im.data[i * 4 + 2] = v; im.data[i * 4 + 3] = 255;
  }
  return encodeGrayCanvas(im, W, H, maxside);
}
function camURL(a, H, W, maxside, fixedHi = null) {
  let mx = 0; for (let i = 0; i < a.length; i++) if (a[i] > mx) mx = a[i];
  const im = new ImageData(W, H);
  if (mx > 1e-12) {
    let hi = fixedHi;
    if (hi === null) { const s = Float32Array.from(a).sort(); hi = Math.max(pct(s, 99.5), mx * 0.35); }
    const inv = 1 / (hi + 1e-8);
    for (let i = 0; i < a.length; i++) {
      const v = Math.sqrt(Math.max(0, Math.min(1, a[i] * inv))) * 255;
      im.data[i * 4] = im.data[i * 4 + 1] = im.data[i * 4 + 2] = v; im.data[i * 4 + 3] = 255;
    }
  } else {
    for (let i = 0; i < a.length; i++) im.data[i * 4 + 3] = 255;
  }
  return encodeGrayCanvas(im, W, H, maxside);
}
const sigmoid = v => 1 / (1 + Math.exp(-v));
function iou(a, b) {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const i = w * h; return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9);
}
const r1 = v => Math.round(v * 10) / 10;

function buildOnnxDfl(o, clsI) {
  const P = o.pred.data, NA = 8400; let anchor = 0;
  for (let j = 1; j < NA; j++) if (P[(4 + clsI) * NA + j] > P[(4 + clsI) * NA + anchor]) anchor = j;
  const offs = [0, 6400, 8000];
  const li = anchor >= 8000 ? 2 : anchor >= 6400 ? 1 : 0, Hl = [80, 40, 20][li], local = anchor - offs[li];
  const gy = Math.floor(local / Hl), gx = local % Hl;
  const bt = o["box" + li].data, nl = Hl * Hl, probs = [], expect = [];
  for (let s = 0; s < 4; s++) {
    const z = []; for (let b = 0; b < 16; b++) z.push(bt[(s * 16 + b) * nl + gy * Hl + gx]);
    const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), sum = e.reduce((p, q) => p + q, 0), pr = e.map(v => v / sum);
    probs.push(pr.map(v => Math.round(v * 1e4) / 1e4)); expect.push(Math.round(pr.reduce((p, v, b) => p + v * b, 0) * 1000) / 1000);
  }
  return { level: li, stride: [8, 16, 32][li], gx, gy, anchor, cls: SAMPLE.names[clsI], score: Math.round(P[(4 + clsI) * NA + anchor] * 1e5) / 1e5, probs, expect };
}
function buildOnnxAttn(o, clsI, boxes, dflInfo) {
  const A = o.attn.data, [heads, T] = o.attn.dims;
  const cb = boxes.find(b => b.cls === clsI), ref = cb ? cb.xyxy : null;
  const qx = ref ? Math.min(19, Math.max(0, Math.floor((ref[0] + ref[2]) / 2 / 32))) : Math.min(19, Math.max(0, Math.floor((dflInfo.gx + 0.5) * dflInfo.stride / 32)));
  const qy = ref ? Math.min(19, Math.max(0, Math.floor((ref[1] + ref[3]) / 2 / 32))) : Math.min(19, Math.max(0, Math.floor((dflInfo.gy + 0.5) * dflInfo.stride / 32)));
  const q = qy * 20 + qx, maps = [];
  for (let h = 0; h < heads; h++) maps.push(grayURL(A.subarray(h * T * T + q * T, h * T * T + (q + 1) * T).map(Math.sqrt), 20, 20, 20));
  return { H: 20, W: 20, heads, qx, qy, qname: SAMPLE.names[clsI], maps };
}
function buildOnnxClass(o, cid, boxes) {
  const scs = [0, 1, 2].map(k => {
    const t = o["cls" + k], [, , H, W] = t.dims, a = t.data, n = H * W, sc = new Float32Array(n), off = cid * n;
    let mx = 0; for (let j = 0; j < n; j++) { const v = sigmoid(a[off + j]); sc[j] = v; if (v > mx) mx = v; }
    return { H, W, sc, mx };
  });
  const clsMax = Math.max(...scs.map(s => s.mx)), scaleHi = Math.max(clsMax, 1e-4);
  const levels = SAMPLE.levels.map((meta, k) => ({ ...meta, heat: camURL(scs[k].sc, scs[k].H, scs[k].W, scs[k].H, scaleHi), maxscore: scs[k].mx }));
  const dfl = buildOnnxDfl(o, cid);
  const attn = buildOnnxAttn(o, cid, boxes, dfl);
  const M80 = new Float32Array(6400);
  for (let y = 0; y < 80; y++) for (let x = 0; x < 80; x++) {
    const v = Math.max(scs[0].sc[y * 80 + x], scs[1].sc[(y >> 1) * 40 + (x >> 1)], scs[2].sc[(y >> 2) * 20 + (x >> 2)]);
    const nv = v / scaleHi; M80[y * 80 + x] = nv * nv;
  }
  const layers = [];
  for (let i = 0; i < 23; i++) {
    const t = o["L" + i], [, C, H, W] = t.dims, a = t.data, n = H * W;
    const mhw = new Float32Array(n); let mSum = 0;
    for (let y = 0; y < H; y++) { const my = Math.min(79, Math.floor(y * 80 / H)) * 80; for (let x = 0; x < W; x++) { const mv = M80[my + Math.min(79, Math.floor(x * 80 / W))]; mhw[y * W + x] = mv; mSum += mv; } }
    const w = new Float32Array(C); let wSum = 0;
    for (let c = 0; c < C; c++) {
      let s = 0, ws = 0; const off = c * n;
      for (let j = 0; j < n; j++) { const v = a[off + j] > 0 ? a[off + j] : 0; s += v; ws += v * mhw[j]; }
      const d = ws / (mSum + 1e-6) - s / n;
      if (d > 0) { w[c] = d; wSum += d; }
    }
    const cam = new Float32Array(n);
    if (wSum > 1e-12) {
      for (let c = 0; c < C; c++) if (w[c] > 0) {
        const wc = w[c], off = c * n;
        for (let j = 0; j < n; j++) { const v = a[off + j]; if (v > 0) cam[j] += wc * v; }
      }
      const top = [...w.keys()].filter(c => w[c] > 0).sort((p, q) => w[q] - w[p]).slice(0, 8);
      const ch = top.map(c => {
        if (!D.layers[i].chPool[String(c)]) D.layers[i].chPool[String(c)] = grayURL(a.subarray(c * n, (c + 1) * n), H, W, Math.min(H, 80));
        return { idx: c, share: Math.round(w[c] / wSum * 1000) / 1000 };
      });
      layers.push({ cam: camURL(cam, H, W, Math.min(H, 96)), active: true, ch });
    } else {
      layers.push({ cam: camURL(cam, H, W, Math.min(H, 96)), active: false, ch: [] });
    }
  }
  const count = boxes.filter(b => b.cls === cid).length;
  return { id: cid, name: SAMPLE.names[cid], maxscore: Math.round(clsMax * 10000) / 10000, count, method: "corr",
    targetInfo: `出力の「${SAMPLE.names[cid]}」確信度マップ（最大 ${clsMax.toFixed(3)}）との空間相関`,
    layers, levels, dfl, attn };
}
async function runModel(img, name) {
  setStatus("モデル（10.6 MB）を読み込み中…"); await nextFrame();
  const sess = await getSession();
  setStatus("推論中…"); await nextFrame();
  const { canvas, x } = letterbox(img);
  const t0 = performance.now();
  const o = await sess.run({ images: new ort.Tensor("float32", x, [1, 3, 640, 640]) });
  const ms = performance.now() - t0;
  setStatus("特徴マップを画像にしています…"); await nextFrame();
  const layers = SAMPLE.layers.map((meta, i) => {
    const t = o["L" + i], [, C, H, W] = t.dims, a = t.data, n = H * W;
    const std = new Float32Array(C), mean = new Float32Array(n);
    for (let c = 0; c < C; c++) {
      let s = 0, s2 = 0; const off = c * n;
      for (let j = 0; j < n; j++) { const v = a[off + j]; s += v; s2 += v * v; mean[j] += Math.abs(v) / C; }
      std[c] = Math.sqrt(Math.max(0, s2 / n - (s / n) ** 2));
    }
    const top = [...std.keys()].sort((p, q) => std[q] - std[p]).slice(0, 8);
    const chPool = {};
    top.forEach(c => { chPool[String(c)] = grayURL(a.subarray(c * n, (c + 1) * n), H, W, Math.min(H, 80)); });
    return { ...meta, mean: grayURL(mean, H, W, Math.min(H, 128)), ch: top.map(c => ({ idx: c })), chPool };
  });
  const levels = SAMPLE.levels.map((meta, k) => {
    const t = o["cls" + k], [, C, H, W] = t.dims, a = t.data, n = H * W, mx = new Float32Array(n);
    for (let j = 0; j < n; j++) { let m = -Infinity; for (let c = 0; c < C; c++) m = Math.max(m, a[c * n + j]); mx[j] = sigmoid(m); }
    let best = 0; for (const v of mx) best = Math.max(best, v);
    return { ...meta, heat: grayURL(mx.map(Math.sqrt), H, W, H), maxscore: best };
  });
  const P = o.pred.data, NA = 8400, cmax = new Float32Array(NA), carg = new Int32Array(NA), clsMax = new Float32Array(80);
  for (let j = 0; j < NA; j++) {
    let m = -1, k = 0;
    for (let c = 0; c < 80; c++) { const v = P[(4 + c) * NA + j]; if (v > clsMax[c]) clsMax[c] = v; if (v > m) { m = v; k = c; } }
    cmax[j] = m; carg[j] = k;
  }
  const cands = [];
  for (let j = 0; j < NA; j++) if (cmax[j] > 0.25) {
    const cx = P[j], cy = P[NA + j], w = P[2 * NA + j], h = P[3 * NA + j];
    cands.push({ xyxy: [r1(cx - w / 2), r1(cy - h / 2), r1(cx + w / 2), r1(cy + h / 2)], conf: Math.round(cmax[j] * 1000) / 1000, cls: carg[j] });
  }
  const boxes = [];
  for (const b of [...cands].sort((p, q) => q.conf - p.conf)) {
    if (boxes.length >= 300) break;
    if (!boxes.some(k => k.cls === b.cls && iou(k.xyxy, b.xyxy) > 0.7)) boxes.push({ ...b, name: SAMPLE.names[b.cls] });
  }
  let clsI = boxes.length ? boxes[0].cls : carg[cmax.indexOf(Math.max(...cmax))];
  const dflD = buildOnnxDfl(o, clsI);
  const attn = buildOnnxAttn(o, clsI, boxes, dflD);
  const detCls = [...new Set(boxes.map(b => b.cls))];
  const classOrder = [...detCls, ...[...Array(80).keys()].filter(c => !detCls.includes(c)).sort((a, b) => clsMax[b] - clsMax[a])];
  const classMeta = {};
  for (const c of classOrder) classMeta[String(c)] = { id: c, name: SAMPLE.names[c], maxscore: Math.round(clsMax[c] * 100000) / 100000, count: boxes.filter(b => b.cls === c).length };
  lastOnnx = o;
  return { ...SAMPLE, sample: false, source: name, orig: [img.naturalWidth, img.naturalHeight], image: canvas.toDataURL("image/jpeg", 0.85),
    layers, levels, candidates: cands.length, cands, boxes, dfl: dflD, attn, attnPool: null, classOrder, classes: {}, classMeta, ms };
}

let busy = false;
async function useFile(file) {
  if (!file || busy) return;
  if (!file.type.startsWith("image/")) { setStatus("画像ファイル（JPEG・PNG など）を選んでください。", true); return; }
  busy = true;
  try {
    const url = URL.createObjectURL(file);
    const img = await loadImg(url).catch(() => { throw new Error("この画像は開けませんでした"); });
    const nd = await runModel(img, file.name);
    URL.revokeObjectURL(url);
    applyData(nd);
    setStatus(`${file.name} · 推論 ${(nd.ms / 1000).toFixed(1)} 秒 · 検出 ${nd.boxes.length} 個`);
  } catch (e) {
    const local = location.protocol === "file:";
    setStatus(local ? "ファイルを直接開いた状態では推論できません。フォルダで uv run python -m http.server -d docs を実行し、http://localhost:8000/yolo11_viz.html を開いてください。" : `推論できませんでした: ${e.message || e}`, true);
  } finally { busy = false; }
}
if (SAMPLE.meta.canInfer) {
  $("upload").onclick = () => $("file").click();
  $("file").addEventListener("change", e => { useFile(e.target.files[0]); e.target.value = ""; });
  $("sample").onclick = () => { applyData(SAMPLE); setStatus(`サンプル（${SAMPLE.source}）に戻しました`); };
  setStatus("ドロップ・貼り付けも可");
  let dragDepth = 0;
  const appEl = $("app");
  appEl.addEventListener("dragenter", e => { e.preventDefault(); dragDepth++; $("input-card")?.classList.add("drop"); });
  appEl.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; $("input-card")?.classList.remove("drop"); } });
  appEl.addEventListener("dragover", e => e.preventDefault());
  appEl.addEventListener("drop", e => { e.preventDefault(); dragDepth = 0; $("input-card")?.classList.remove("drop"); useFile(e.dataTransfer.files[0]); });
  addEventListener("paste", e => { const f = [...(e.clipboardData?.files || [])].find(f => f.type.startsWith("image/")); if (f) useFile(f); });
} else {
  $("imgbar").hidden = true;
  setStatus("");
}
