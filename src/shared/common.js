/* ================= 共通ヘルパー・描画・クラス/関節選択（全ページ共有） ================= */
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const fmt = n => n.toLocaleString("en-US");
const fmtScore = v => v <= 0 ? "0.00" : v < 0.01 ? v.toFixed(4) : v.toFixed(2);
const tup = a => !a ? "unknown" : a.length ? "(" + a.join(",") + ")" : "scalar";
const canv = (attrs, w, h) => `<canvas ${attrs} style="width:${w}px;height:${h || w}px"></canvas>`;
const BLANK_IMG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

/* ---------- 演算ファミリー・ラベル・コードハイライト・ONNX インスペクタ ---------- */
const OP_FAM = {
  conv: "conv", conv_transpose2d: "conv", convtranspose: "conv", linear: "conv", gemm: "conv",
  chunk: "structure", split: "structure", cat: "structure", concat: "structure", view: "structure", reshape: "structure",
  transpose: "structure", permute: "structure", flatten: "structure", contiguous: "structure", unsqueeze: "structure", squeeze: "structure",
  clone: "structure", getitem: "structure", setitem: "structure", slice: "structure", interpolate: "structure", resize: "structure", pad: "structure",
  layer_norm: "structure", layernormalization: "structure", batch_norm: "structure", cast: "structure", float: "structure", where: "structure", expand: "structure", gather: "structure", gatherelements: "structure",
  add: "ff", sub: "ff", mul: "ff", div: "ff", silu: "ff", relu: "ff", gelu: "ff", erf: "ff", exp: "ff", log: "ff", clip: "ff", clamp: "ff",
  max_pool2d: "router", maxpool: "router", avg_pool2d: "router", averagepool: "router", globalaveragepool: "router", adaptive_avg_pool2d: "router",
  reducemax: "router", reducesum: "router", topk: "router",
  matmul: "attention", softmax: "attention", gridsample: "attention", grid_sampler: "attention", multi_head_attention_forward: "attention",
  sigmoid: "output", argmax: "output",
};

const ONNX_OP_SHORT = {
  Add: "+ Add", Sub: "− Sub", Mul: "× Mul", Div: "÷ Div", MatMul: "@ MatMul",
  Sigmoid: "Sigmoid", Softmax: "Softmax", Relu: "ReLU", Concat: "Concat",
  Split: "Split", Slice: "Slice", Reshape: "Reshape", Transpose: "Transpose",
  GridSample: "GridSample", ArgMax: "ArgMax", TopK: "TopK",
  GlobalAveragePool: "GlobalAvgPool", LayerNormalization: "LayerNorm",
};

function onnxOpLabel(u, resizeLabel = "Resize") {
  const cmt = u.cmt || "";
  if (u.onnxOp === "Conv") {
    const [, k] = /^(\d+×\d+)/.exec(cmt) || [];
    return `Conv${k ? " " + k : ""}${cmt.includes("s2") ? " s2" : ""}${cmt.includes("dw") ? " dw" : ""}`;
  }
  if (u.onnxOp === "ConvTranspose") {
    const [, k] = /^(\d+×\d+)/.exec(cmt) || [];
    const up = /↑\d+/.exec(cmt);
    return `ConvT${k ? " " + k : ""}${up ? " " + up[0] : ""}`;
  }
  if (u.onnxOp === "Gemm") return `Gemm ${cmt}`.trim();
  if (u.onnxOp === "MaxPool") return `MaxPool ${cmt}`.trim();
  if (u.onnxOp === "AveragePool") return `AvgPool ${cmt}`.trim();
  if (u.onnxOp === "Resize") return resizeLabel;
  return ONNX_OP_SHORT[u.onnxOp] || u.onnxOp;
}

function hlCode(t) {
  const h = t.indexOf("#"), code = h < 0 ? t : t.slice(0, h), cm = h < 0 ? "" : t.slice(h);
  const c = esc(code).replace(
    /(\b(?:def|class|return|import|as|self)\b)|(\b(?:F|torch|nn|onnx)\.\w+|\.(?:chunk|split|view|reshape|transpose|permute|flatten|contiguous|softmax|unsqueeze|sigmoid|sum)(?=\())|(\b(?:x\d*(?:_\d+)?|o\d+(?:_\d+)?)\b)/g,
    (m, k, f, v) => k ? `<span class="k">${k}</span>` : f ? `<span class="f">${f}</span>` : `<span class="v">${v}</span>`,
  );
  return c + (cm ? `<span class="c">${esc(cm)}</span>` : "");
}

function renderOnnxInspector(u) {
  let d = "";
  const attrEntries = Object.entries(u.attrs || {});
  if (attrEntries.length) {
    d += `<div class="sec">ONNX Attributes (${attrEntries.length})</div><div class="onnx-kv">`;
    for (const [ak, av] of attrEntries) {
      d += `<span><b>${esc(ak)}</b>${esc(Array.isArray(av) ? "[" + av.join(", ") + "]" : String(av))}</span>`;
    }
    d += `</div>`;
  }
  d += `<div class="sec">ONNX Inputs (${u.inputs.length}) &amp; Outputs (${u.outputs.length})</div><table class="ops">`;
  for (const inp of u.inputs) {
    const sh = inp.shape ? tup(inp.shape) : "unknown";
    const initBadge = inp.init ? `<span class="onnx-init-tag">WEIGHT · ${fmt(inp.init.params)} params</span>` : "";
    const stHtml = inp.init && inp.init.stats
      ? `<div class="onnx-stats">min=${inp.init.stats.min} · max=${inp.init.stats.max} · mean=${inp.init.stats.mean} · std=${inp.init.stats.std}</div>`
      : "";
    d += `<tr><td class="fn">IN</td><td><div><b>${esc(inp.name)}</b>${initBadge}</div><div style="color:var(--muted)">${esc(inp.dtype)} ${esc(sh)}</div>${stHtml}</td></tr>`;
  }
  for (const out of u.outputs) {
    const sh = out.shape ? tup(out.shape) : "unknown";
    d += `<tr><td class="fn">OUT</td><td><div><b>${esc(out.name)}</b></div><div style="color:var(--muted)">${esc(out.dtype)} ${esc(sh)}</div></td></tr>`;
  }
  return d + `</table>`;
}

// カラーマップ（紺→青緑→琥珀→白）
const STOPS = [[0, [8, 12, 24]], [0.3, [24, 70, 110]], [0.55, [60, 165, 180]], [0.8, [242, 165, 65]], [1, [255, 246, 220]]];
const LUT = new Uint8ClampedArray(256 * 3);
for (let i = 0; i < 256; i++) {
  const t = i / 255; let k = 0; while (k < STOPS.length - 2 && t > STOPS[k + 1][0]) k++;
  const [t0, c0] = STOPS[k], [t1, c1] = STOPS[k + 1], u = (t - t0) / (t1 - t0);
  for (let j = 0; j < 3; j++) LUT[i * 3 + j] = c0[j] + (c1[j] - c0[j]) * u;
}

const imgCache = new Map();
function loadImg(src) {
  if (!imgCache.has(src)) imgCache.set(src, new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src; }));
  return imgCache.get(src);
}
async function colorized(src, canvas) {
  const im = await loadImg(src || BLANK_IMG);
  const c = canvas || document.createElement("canvas");
  c.width = im.width; c.height = im.height;
  const g = c.getContext("2d"); g.drawImage(im, 0, 0);
  const d = g.getImageData(0, 0, c.width, c.height);
  for (let p = 0; p < d.data.length; p += 4) { const v = d.data[p]; d.data[p] = LUT[v * 3]; d.data[p + 1] = LUT[v * 3 + 1]; d.data[p + 2] = LUT[v * 3 + 2]; }
  g.putImageData(d, 0, 0); return c;
}
const colorCache = new Map();
function colorURL(src) {
  const key = src || BLANK_IMG;
  if (!colorCache.has(key)) colorCache.set(key, colorized(key).then(c => c.toDataURL()));
  return colorCache.get(key);
}
async function overlayImg(canvas, baseSrc, heatSrc, alpha = 0.68, size = 640) {
  const base = await loadImg(baseSrc);
  canvas.width = size; canvas.height = size;
  const g = canvas.getContext("2d"); g.drawImage(base, 0, 0, size, size);
  if (heatSrc) {
    const h = await colorized(heatSrc);
    g.globalAlpha = alpha; g.imageSmoothingEnabled = false; g.drawImage(h, 0, 0, size, size); g.globalAlpha = 1;
  }
  return g;
}

const CLS_PAL = ["#d64f78", "#4c8a34", "#7c4dba", "#d0661f", "#23877b", "#b85d99", "#5c7cfa", "#e67700"];
const CLS_COLOR = n => {
  if (n === "bus") return "#f2a541";
  if (n === "person") return "#2f9fc0";
  let h = 0; for (let i = 0; i < String(n).length; i++) h = (h * 31 + String(n).charCodeAt(i)) | 0;
  return CLS_PAL[Math.abs(h) % CLS_PAL.length];
};
function drawBoxes(g, boxes, namesMap, s = 1, lw = 3, label = true) {
  for (const b of boxes) {
    const name = b.name || namesMap[b.cls];
    const col = CLS_COLOR(name);
    g.strokeStyle = col; g.lineWidth = lw;
    let lx, ly;
    if (b.xywhr) {
      const [cx, cy, bw, bh, ang] = b.xywhr;
      g.save();
      g.translate(cx * s, cy * s);
      g.rotate(ang);
      g.strokeRect(-bw * s / 2, -bh * s / 2, bw * s, bh * s);
      g.restore();
      lx = b.xyxy[0] * s; ly = b.xyxy[1] * s;
    } else {
      const [x1, y1, x2, y2] = b.xyxy.map(v => v * s);
      g.strokeRect(x1, y1, x2 - x1, y2 - y1);
      lx = x1; ly = y1;
    }
    if (label) {
      const fs = Math.max(10, Math.round(15 * s * 1.3));
      const angTxt = b.angleDeg !== undefined ? ` ${b.angleDeg}°` : "";
      const t = `${name} ${b.conf.toFixed(2)}${angTxt}`;
      g.font = `600 ${fs}px ui-monospace, monospace`;
      const w = g.measureText(t).width + 6;
      const ty = ly - fs - 4 < 0 ? ly : ly - fs - 4;
      g.fillStyle = col; g.fillRect(lx - lw / 2, ty, w, fs + 4);
      g.fillStyle = "#10141f"; g.fillText(t, lx + 2, ty + fs);
    }
  }
}
const maskCache = new Map();
function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
async function tintedMask(src, hex) {
  const key = src + "|" + hex;
  if (!maskCache.has(key)) {
    maskCache.set(key, loadImg(src).then(im => {
      const c = document.createElement("canvas"); c.width = im.width; c.height = im.height;
      const g = c.getContext("2d"); g.drawImage(im, 0, 0);
      const d = g.getImageData(0, 0, c.width, c.height), [r, gr, bl] = hexToRgb(hex);
      for (let p = 0; p < d.data.length; p += 4) {
        const a = d.data[p];
        d.data[p] = r; d.data[p + 1] = gr; d.data[p + 2] = bl; d.data[p + 3] = a;
      }
      g.putImageData(d, 0, 0); return c;
    }));
  }
  return maskCache.get(key);
}
async function drawSegMasks(g, boxes, namesMap, size = 640, alpha = 0.45) {
  const list = boxes.filter(b => b.mask);
  if (!list.length) return;
  const canvases = await Promise.all(list.map(b => tintedMask(b.mask, CLS_COLOR(b.name || namesMap[b.cls]))));
  g.save();
  g.globalAlpha = alpha;
  for (const c of canvases) g.drawImage(c, 0, 0, size, size);
  g.restore();
}
const LIMB_COL = i => i < 4 ? "#38bdf8" : i < 9 ? "#f59e0b" : i < 12 ? "#22c55e" : "#ec4899";
function drawPoseSkeletons(g, boxes, poseMeta, s = 1, confThres = 0.25, focusKpt = null) {
  if (!poseMeta) return;
  const sk = poseMeta.skeleton || [];
  g.save();
  g.lineCap = "round";
  for (const b of boxes) {
    if (!b.kpts) continue;
    const lw = Math.max(1.5, 3 * s), rad = Math.max(2, 4 * s);
    sk.forEach(([a, c], li) => {
      const pa = b.kpts[a], pc = b.kpts[c];
      if (!pa || !pc || pa[2] < confThres || pc[2] < confThres) return;
      g.globalAlpha = focusKpt === null || focusKpt === a || focusKpt === c ? 1 : 0.25;
      g.strokeStyle = LIMB_COL(li); g.lineWidth = lw;
      g.beginPath(); g.moveTo(pa[0] * s, pa[1] * s); g.lineTo(pc[0] * s, pc[1] * s); g.stroke();
    });
    b.kpts.forEach(([x, y, cf], ki) => {
      if (cf < confThres) return;
      const isFocus = focusKpt !== null && ki === focusKpt;
      g.globalAlpha = focusKpt === null || isFocus ? 1 : 0.25;
      const r = isFocus ? rad * 1.9 : rad;
      g.fillStyle = isFocus ? "#ffc83d" : (ki < 5 ? "#38bdf8" : ki < 11 ? "#f59e0b" : "#ec4899");
      g.beginPath(); g.arc(x * s, y * s, r, 0, Math.PI * 2); g.fill();
      g.strokeStyle = isFocus ? "#111" : "#fff"; g.lineWidth = Math.max(1, (isFocus ? 2.4 : 1.2) * s); g.stroke();
    });
  }
  g.restore();
}
function drawDflAnchorBox(g, f, s = 1, lw = 3, label = true) {
  const st = f.stride, cx = (f.gx + 0.5) * st, cy = (f.gy + 0.5) * st;
  const [l, t, r, b] = f.expect.map(e => e * st);
  const x1 = (cx - l) * s, y1 = (cy - t) * s, w = (l + r) * s, h = (t + b) * s;
  const col = CLS_COLOR(f.cls);
  g.save();
  g.strokeStyle = col; g.lineWidth = lw; g.setLineDash([Math.max(4, 9 * s), Math.max(3, 6 * s)]);
  g.strokeRect(x1, y1, w, h); g.setLineDash([]);
  if (label) {
    const fs = Math.max(10, Math.round(15 * s * 1.3)), txt = `${f.cls} ${fmtScore(f.score)} (最大)`;
    g.font = `600 ${fs}px ui-monospace, monospace`;
    const tw = g.measureText(txt).width + 6;
    const ly = y1 - fs - 4 < 0 ? y1 + h : y1 - fs - 4;
    g.fillStyle = col; g.fillRect(x1 - lw / 2, ly, tw, fs + 4);
    g.fillStyle = "#10141f"; g.fillText(txt, x1 + 2, ly + fs);
  }
  g.restore();
}
function drawDflFigure(canvas, baseSrc, f) {
  return overlayImg(canvas, baseSrc, null).then(g => {
    const st = f.stride, cx = (f.gx + 0.5) * st, cy = (f.gy + 0.5) * st, [l, t, r, b] = f.expect.map(e => e * st);
    g.strokeStyle = CLS_COLOR(f.cls); g.lineWidth = 4; g.strokeRect(cx - l, cy - t, l + r, t + b);
    g.strokeStyle = "#fff"; g.lineWidth = 3; g.setLineDash([10, 7]);
    g.beginPath(); g.moveTo(cx - l, cy); g.lineTo(cx + r, cy); g.moveTo(cx, cy - t); g.lineTo(cx, cy + b); g.stroke(); g.setLineDash([]);
    g.fillStyle = "#fff"; g.beginPath(); g.arc(cx, cy, 8, 0, 7); g.fill();
  });
}

function dflSVG(f) {
  const names = ["左", "上", "右", "下"];
  if (!f.probs) {
    const W = 260, rowH = 28, mx = Math.max(1, ...f.expect.map(v => Math.abs(v)));
    let s = "";
    f.expect.forEach((v, k) => {
      const y = 6 + k * rowH, bw = Math.max(2, Math.abs(v) / mx * (W - 110));
      s += `<text x="0" y="${y + 13}">${names[k]}</text>`;
      s += `<rect class="bar" x="22" y="${y + 3}" width="${bw.toFixed(1)}" height="12" rx="2" opacity="0.85"/>`;
      s += `<text x="${28 + bw}" y="${y + 13}">${v.toFixed(2)} (${Math.round(v * f.stride)}px)</text>`;
    });
    return `<div class="t">4 辺の直接予測値（grid 単位 / px）</div><svg width="${W}" height="${6 + 4 * rowH}">${s}</svg>`;
  }
  const W = 150, H = 70; let s = "";
  f.probs.forEach((p, k) => {
    const ox = (k % 2) * (W + 18), oy = Math.floor(k / 2) * (H + 26), bw = W / 16, mx = Math.max(...p);
    s += `<text x="${ox}" y="${oy + 11}">${names[k]} · 期待値 ${f.expect[k].toFixed(2)}</text>`;
    p.forEach((v, j) => { const h = v / mx * (H - 24); s += `<rect class="bar" x="${ox + j * bw}" y="${oy + H - h}" width="${bw - 1.5}" height="${h}" opacity="${0.3 + 0.7 * v / mx}"/>`; });
    const ex = ox + (f.expect[k] + 0.5) * bw;
    s += `<line class="ex" x1="${ex}" x2="${ex}" y1="${oy + 16}" y2="${oy + H}"/><text x="${ox}" y="${oy + H + 11}">0</text><text x="${ox + W - 10}" y="${oy + H + 11}">15</text>`;
  });
  return `<div class="t">softmax(16 段階) と期待値（橙の線）</div><svg width="${2 * W + 18}" height="${2 * (H + 26)}">${s}</svg>`;
}
function segCoeffSVG(box) {
  const mc = box.mc || [], W = 310, H = 92, mx = Math.max(0.5, ...mc.map(Math.abs)), mid = 48, bw = W / mc.length;
  let s = `<line x1="0" y1="${mid}" x2="${W}" y2="${mid}" stroke="var(--rule)" stroke-width="1"/>`;
  mc.forEach((v, k) => {
    const h = Math.abs(v) / mx * 36, y = v >= 0 ? mid - h : mid, col = v >= 0 ? "var(--ff)" : "var(--router)";
    s += `<rect x="${(k * bw + 1).toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(2, bw - 2).toFixed(1)}" height="${Math.max(1, h).toFixed(1)}" fill="${col}" opacity="0.85"><title>P${k}: ${v >= 0 ? "+" : ""}${v.toFixed(3)}</title></rect>`;
  });
  s += `<text x="0" y="10">正の係数 (青) / 負の係数 (橙) · 最大 |c|=${mx.toFixed(2)}</text><text x="0" y="${H - 2}">P0</text><text x="${W}" y="${H - 2}" text-anchor="end">P31</text>`;
  return `<div class="t">マスク係数 32ch（${esc(box.name)} ${box.conf.toFixed(2)}）</div><svg width="${W}" height="${H}">${s}</svg>`;
}
function histSVG(v, title = "値の分布（橙の線 = 0）", W = 172) {
  const H = 58, mx = Math.max(...v.hist, 1), bw = W / v.hist.length; let s = "";
  v.hist.forEach((c, j) => { const h = c ? Math.max(1.5, c / mx * H) : 0; s += `<rect class="bar" x="${j * bw}" y="${14 + H - h}" width="${bw - 1}" height="${h}"/>`; });
  if (v.min < 0 && v.max > 0) { const zx = (0 - v.range[0]) / (v.range[1] - v.range[0]) * W; s += `<line class="ex" x1="${zx}" x2="${zx}" y1="12" y2="${14 + H}"/>`; }
  s += `<text x="0" y="9">平均 ${v.mean} · 標準偏差 ${v.std}</text><text x="0" y="${H + 26}">${v.min}</text><text x="${W}" y="${H + 26}" text-anchor="end">${v.max}</text>`;
  return `<div class="t">${title}</div><svg width="${W}" height="${H + 30}">${s}</svg>`;
}
function renderClassQuickBar(D, selCls) {
  const nc = Object.keys(D.names).length;
  if (selCls !== null) {
    const nm = D.names[selCls];
    return `<div class="cls-quick"><span class="lbl">表示クラス:</span>`
      + `<span class="mini active">ch${selCls} ${esc(nm)}</span>`
      + `<button type="button" class="mini" data-set-cls="">全クラスに戻す</button>`
      + (nc > 1 ? `<button type="button" class="act-btn" data-open-picker="1">${nc}ch から変更 ▾</button>` : "") + `</div>`;
  }
  const det = [...new Set(D.boxes.map(b => b.cls))];
  let s = `<div class="cls-quick"><span class="lbl">クラス（${nc}ch）:</span>`;
  s += `<button type="button" class="mini active" data-set-cls="">全クラス</button>`;
  for (const cid of det.slice(0, 5)) s += `<button type="button" class="mini" data-set-cls="${cid}">ch${cid} ${esc(D.names[cid])}</button>`;
  if (nc > 1) s += `<button type="button" class="act-btn" data-open-picker="1">${nc}ch から選ぶ ▾</button>`;
  return s + `</div>`;
}

// クラス / 関節選択 UI（ドロップダウン + 検索・ソート付きグリッドドロワー + 左図バッジ）を共通管理
function createClassPicker({ getData, getSelected, getClassInfo, onSelect, itemLabel = "クラス", unitSuffix = "ch", idPrefix = "ch", allLabel = "全クラス" }) {
  let sort = "score", query = "", open = false;
  const getNames = D => D.pickerNames || D.names;
  function renderGrid() {
    const D = getData(), selCls = getSelected(), nmap = getNames(D), nc = Object.keys(nmap).length;
    $("cls-sort-score").classList.toggle("active", sort === "score");
    $("cls-sort-id").classList.toggle("active", sort === "id");
    const base = sort === "id"
      ? (D.classOrder && D.classOrder.length < nc ? [...D.classOrder].sort((a, b) => a - b) : [...Array(nc).keys()])
      : (D.classOrder || [...Array(nc).keys()]);
    const list = query ? base.filter(cid => {
      const nm = String(nmap[cid] || "").toLowerCase();
      return nm.includes(query) || String(cid) === query || (`${idPrefix}${cid}`).includes(query) || (`${idPrefix} ${cid}`).includes(query);
    }) : base;
    $("cls-grid").innerHTML = list.map(cid => {
      const m = getClassInfo(cid), active = selCls === cid ? " active" : "", det = m.count > 0 ? " det" : "";
      const pctW = Math.min(100, Math.round(Math.sqrt(Math.max(0, m.maxscore)) * 100));
      const col = m.count > 0 ? CLS_COLOR(m.name) : "var(--accent-ink)";
      const dot = m.count > 0 ? `<span class="det-dot" style="background:${col};width:7px;height:7px"></span>` : "";
      return `<button type="button" class="cls-chip${active}${det}" data-cid="${cid}" title="${idPrefix}${cid}: ${esc(m.name)} (最大 ${fmtScore(m.maxscore)}${m.count ? ` · 検出 ${m.count}` : ""})">`
        + `${dot}<span class="ch">${cid}</span><span class="nm">${esc(m.name)}</span><span class="sc">${fmtScore(m.maxscore)}</span>`
        + `<span class="bar"><i style="width:${pctW}%;background:${col}"></i></span></button>`;
    }).join("") || `<div class="formula">「${esc(query)}」に一致する${itemLabel}はありません</div>`;
  }
  function toggle(want) {
    open = want ?? !open;
    $("cls-drawer").hidden = !open;
    const btn = $("cls-picker-btn");
    btn.classList.toggle("active", open);
    btn.setAttribute("aria-expanded", String(open));
    if (open) { renderGrid(); $("cls-search").focus(); }
  }
  function syncControls() {
    const selCls = getSelected(), el = $("cls-sel");
    el.value = selCls === null ? "" : String(selCls);
    el.classList.toggle("filtered", selCls !== null);
    $("cls-clear").hidden = selCls === null;
    if (open) renderGrid();
  }
  function populate() {
    const D = getData(), el = $("cls-sel"), order = D.classOrder || [], nmap = getNames(D), nc = Object.keys(nmap).length;
    if (!order.length) { $("cls-bar").hidden = true; return; }
    $("cls-bar").hidden = false;
    const lbl = $("cls-bar").querySelector(".lbl");
    if (lbl) lbl.textContent = `${itemLabel} (${nc}${unitSuffix}):`;
    $("cls-picker-btn").hidden = nc <= 1;
    $("cls-picker-btn").textContent = `${nc}${unitSuffix} 一覧`;
    $("cls-clear").textContent = `× ${allLabel}`;
    const det = order.filter(c => getClassInfo(c).count > 0), other = order.filter(c => getClassInfo(c).count === 0);
    let html = `<option value="">${allLabel} (${nc}${unitSuffix})</option>`;
    if (det.length) {
      html += `<optgroup label="検出された${itemLabel}（≥ 0.25）">`;
      for (const c of det) { const m = getClassInfo(c); html += `<option value="${c}">${idPrefix}${c}: ${esc(m.name)}（${m.count}個 · ${fmtScore(m.maxscore)}）</option>`; }
      html += `</optgroup>`;
    }
    if (other.length) {
      html += `<optgroup label="その他の${itemLabel}（${other.length}個 · 確信度順）">`;
      for (const c of other) { const m = getClassInfo(c); html += `<option value="${c}">${idPrefix}${c}: ${esc(m.name)}（${fmtScore(m.maxscore)}）</option>`; }
      html += `</optgroup>`;
    }
    el.innerHTML = html;
    syncControls();
  }
  $("cls-sel").addEventListener("change", e => onSelect(e.target.value));
  $("cls-clear").onclick = () => onSelect(null);
  $("diag-cls").onclick = () => onSelect(null);
  $("cls-picker-btn").onclick = () => toggle();
  $("cls-drawer-close").onclick = () => toggle(false);
  $("cls-drawer-all").onclick = () => { onSelect(null); toggle(false); };
  $("cls-sort-score").onclick = () => { sort = "score"; renderGrid(); };
  $("cls-sort-id").onclick = () => { sort = "id"; renderGrid(); };
  $("cls-search").addEventListener("input", e => { query = e.target.value.trim().toLowerCase(); renderGrid(); });
  $("cls-grid").addEventListener("click", e => {
    const ch = e.target.closest(".cls-chip[data-cid]");
    if (ch) { onSelect(+ch.dataset.cid); toggle(false); }
  });
  return { populate, syncControls, toggle, renderGrid };
}

function bindDivider(div, a, b, minPx = 80) {
  div.addEventListener("pointerdown", e => {
    e.preventDefault(); div.setPointerCapture(e.pointerId); div.classList.add("dragging");
    const pa = $(a), pb = $(b), ra = pa.getBoundingClientRect(), rb = pb.getBoundingClientRect();
    const col = getComputedStyle(div.parentElement).flexDirection === "column";
    const total = col ? ra.height + rb.height : ra.width + rb.width, start = col ? e.clientY : e.clientX, a0 = col ? ra.height : ra.width;
    const move = ev => { const v = Math.max(minPx, Math.min(total - minPx, a0 + (col ? ev.clientY : ev.clientX) - start)) / total; pa.style.flex = `${v} 1 0`; pb.style.flex = `${1 - v} 1 0`; };
    const up = () => { div.classList.remove("dragging"); div.removeEventListener("pointermove", move); div.removeEventListener("pointerup", up); };
    div.addEventListener("pointermove", move); div.addEventListener("pointerup", up);
  });
}
