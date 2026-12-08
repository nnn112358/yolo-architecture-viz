const D = /*__HEAD_DATA__*/;
const HEAD_ONNX = /*__HEAD_ONNX__*/;
const IS_POSE = D.headType === "pose";
const IS_SEG = D.headType === "seg";
const REG_MAX = D.regMax ?? 16;
const HEAD_KEY = D.modelId || (IS_POSE ? "yolo11_pose" : IS_SEG ? "yolo11_seg" : "yolo11");
const HEAD_NAME = D.headCls ? `${D.headCls} Head` : (IS_POSE ? "Pose Head" : IS_SEG ? "Segment Head" : "Detect Head");
const OUT_SHAPE = D.outShape || [1, 84, 8400];
const PICK_NAMES = D.pickerNames || D.names;
const overlay = (canvas, heatSrc, alpha = 0.68, size = 640) => overlayImg(canvas, D.image, heatSrc, alpha, size);

function hl(t) {
  const h = t.indexOf("#"), code = h < 0 ? t : t.slice(0, h), cm = h < 0 ? "" : t.slice(h);
  const c = esc(code).replace(/(\b(?:F|torch|nn|onnx)\.\w+|\.(?:view|softmax|sigmoid|sum)(?=\())|(\b(?:x\d*(?:_\d+)?|o\d+(?:_\d+)?)\b)/g,
    (m, f, v) => f ? `<span class="f">${f}</span>` : `<span class="v">${v}</span>`);
  return c + (cm ? `<span class="c">${esc(cm)}</span>` : "");
}
const UFAM = {
  conv: "conv", convtranspose: "conv", concat: "structure", split: "structure", slice: "structure",
  reshape: "structure", transpose: "structure", resize: "structure",
  add: "ff", sub: "ff", mul: "ff", div: "ff",
  maxpool: "router", averagepool: "router", matmul: "attention", softmax: "attention", sigmoid: "output",
};
function onnxLabel(u) {
  if (u.onnxOp === "Conv") {
    const [, k] = /^(\d+×\d+)/.exec(u.cmt || "") || [];
    return `Conv${k ? " " + k : ""}${u.cmt.includes("s2") ? " s2" : ""}${u.cmt.includes("dw") ? " dw" : ""}`;
  }
  if (u.onnxOp === "ConvTranspose") {
    const [, k] = /^(\d+×\d+)/.exec(u.cmt || "") || [];
    const up = /↑\d+/.exec(u.cmt || "");
    return `ConvT${k ? " " + k : ""}${up ? " " + up[0] : ""}`;
  }
  if (u.onnxOp === "Resize") return "Resize ×2";
  return ({ Add: "+ Add", Sub: "− Sub", Mul: "× Mul", Div: "÷ Div", Sigmoid: "Sigmoid", Softmax: "Softmax", Concat: "Concat", Split: "Split", Slice: "Slice", Reshape: "Reshape", Transpose: "Transpose" })[u.onnxOp] || u.onnxOp;
}

/* ================= 状態 ================= */
const BOX_IDS = D.boxIds || ["cv2_0", "cv2_1", "cv2_2", "dfl"];
const CLS_IDS = D.clsIds || ["cv3_0_0", "cv3_0_1", "cv3_1_0", "cv3_1_1", "cv3_2", "sig"];
const EXTRA_IDS = IS_POSE ? ["cv4_0", "cv4_1", "cv4_2", "kpt"] : IS_SEG ? ["cv4_0", "cv4_1", "cv4_2"] : [];
const PROTO_IDS = IS_SEG ? (D.protoIds || ["proto_cv1", "proto_up", "proto_cv2", "proto_cv3"]) : [];
const NAV_ORDER = ["in", ...BOX_IDS, ...CLS_IDS, ...EXTRA_IDS, ...PROTO_IDS, "out"];
const CAM_STAGES = new Set([
  "in", "cv2_0", "cv2_1", "cv2_2",
  "cv3_0", "cv3_1", "cv3_0_0", "cv3_0_1", "cv3_1_0", "cv3_1_1",
  ...(IS_POSE || IS_SEG ? ["cv4_0", "cv4_1", "cv4_2"] : []),
  ...(IS_SEG ? PROTO_IDS : []),
]);

let selScale = IS_SEG ? 0 : 2, selStage = IS_POSE ? "kpt" : IS_SEG ? "proto_cv3" : "cv3_2", selFn = null, selCls = null, selInst = 0, showAllProtos = false, mode = "sel", showHeat = false;
let gran = "onnx"; // "onnx" (ONNX 原始演算粒度) | "pytorch" (PyTorch 関数粒度)
let thumbSize = IS_SEG ? 32 : IS_POSE ? 36 : 44;
const expandedStages = new Set();

const curScale = () => D.scales[selScale];
const clsData = () => selCls === null ? null : D.classes[String(selCls)] || null;
const filteredBoxes = () => (IS_POSE || selCls === null) ? D.boxes : D.boxes.filter(b => b.cls === selCls);
const filteredCands = () => (IS_POSE || selCls === null) ? D.cands : D.cands.filter(c => c.cls === selCls);
const stageFam = sid => sid === "in" ? "structure"
  : (sid === "out" || sid === "sig" || sid === "kpt" || sid === "proto_cv3") ? "output"
  : (sid === "dfl" || sid.startsWith("proto_")) ? "router"
  : sid.startsWith("cv2") ? "ff"
  : sid.startsWith("cv4") ? "attention" : "conv";
const ptFnListOf = (s, sid) => (D.scales[s].stages[sid] && D.scales[s].stages[sid].funcs) || [];
const onnxListOf = (s, sid) => (HEAD_ONNX.scales[s] && HEAD_ONNX.scales[s][sid]) || [];
const fnListOf = (s, sid) => gran === "onnx" ? onnxListOf(s, sid) : ptFnListOf(s, sid);
const PT_FN_TOTAL = D.stageOrder.reduce((acc, sid) => {
  const shared = sid === "dfl" || sid === "sig" || sid === "kpt" || sid.startsWith("proto_");
  return acc + (shared ? ptFnListOf(0, sid).length : [0, 1, 2].reduce((a, s) => a + ptFnListOf(s, sid).length, 0));
}, 0);
const tup = a => !a ? "unknown" : a.length ? "(" + a.join(",") + ")" : "scalar";
function fnResolved(s, sid, k) {
  const st = D.scales[s].stages[sid], fn = st && st.funcs && st.funcs[k];
  if (!fn) return null;
  if (fn.sameAsStage) {
    return {
      ...fn,
      mean: st.mean,
      ch: st.ch.slice(0, 4).map(c => ({ idx: c.idx, img: st.chPool[String(c.idx)] })),
      stats: st.stats,
    };
  }
  return fn;
}
function activeMapSrc() {
  if (selFn !== null && selStage !== "out") {
    if (gran === "onnx") {
      const op = onnxListOf(selScale, selStage)[selFn];
      if (op && op.ptFn !== null && op.ptFn !== undefined) {
        const fd = fnResolved(selScale, selStage, op.ptFn);
        if (fd && fd.mean) return fd.mean;
      }
    } else {
      const fd = fnResolved(selScale, selStage, selFn);
      if (fd && fd.mean) return fd.mean;
    }
  }
  return selStage === "out" ? BLANK_IMG : stageMapSrc(selScale, selStage);
}

function stageMapSrc(s, sid) {
  const st = D.scales[s].stages[sid], cd = clsData();
  if (!cd) return st.mean;
  const sc = cd.scales[s];
  if (IS_POSE) {
    if (sid === "kpt") return sc.visProbImg || BLANK_IMG;
    if (sid === "cv4_2") return sc.visLogitImg || BLANK_IMG;
    if (sid === "cv3_2") return sc.logitImg;
    if (sid === "sig") return sc.sigImg || BLANK_IMG;
    if (sid === "dfl") return sc.dflCam || BLANK_IMG;
    if (CAM_STAGES.has(sid)) return (sc.cams[sid] && sc.cams[sid].cam) || BLANK_IMG;
    return st.mean;
  }
  if (sid === "cv3_2") return sc.logitImg;
  if (sid === "sig") return sc.sigImg || BLANK_IMG;
  if (sid === "dfl") return sc.dflCam || BLANK_IMG;
  if (CAM_STAGES.has(sid)) return (sc.cams[sid] && sc.cams[sid].cam) || BLANK_IMG;
  return st.mean;
}
const stageThumbKey = (s, sid) => `${s}:${sid}:${selCls === null ? "all" : selCls}`;

function renderQuickBar() {
  if (!IS_POSE) return renderClassQuickBar(D, selCls);
  if (selCls !== null) {
    return `<div class="cls-quick"><span class="lbl">表示関節:</span>`
      + `<span class="mini active">kpt${selCls} ${esc(PICK_NAMES[selCls])}</span>`
      + `<button type="button" class="mini" data-set-cls="">全 17 関節に戻す</button>`
      + `<button type="button" class="act-btn" data-open-picker="1">17 関節から変更 ▾</button></div>`;
  }
  const topIds = [0, 5, 6, 7, 9, 11];
  let s = `<div class="cls-quick"><span class="lbl">関節 (17点):</span><button type="button" class="mini active" data-set-cls="">全 17 関節</button>`;
  for (const kid of topIds) s += `<button type="button" class="mini" data-set-cls="${kid}">${kid}:${esc(PICK_NAMES[kid])}</button>`;
  return s + `<button type="button" class="act-btn" data-open-picker="1">17 関節から選ぶ ▾</button></div>`;
}

/* ================= 左ペイン: SVG 構造図 ================= */
const svgThumb = {};
let geo = null, zoom = 1;
const FN_HEAD = 22, FN_H = 34, FN_GAP = 10, FN_PAD = 8;
function nodeDims() {
  const minW = IS_SEG ? 182 : IS_POSE ? 182 : 204;
  if (thumbSize <= 48) return { nw: Math.max(minW, thumbSize + (IS_SEG ? 142 : IS_POSE ? 136 : 150)), nh: Math.max(54, thumbSize + 20), gapY: 16, stack: false };
  return { nw: Math.max(minW, thumbSize + 26), nh: 22 + thumbSize + 22, gapY: 16, stack: true };
}
function stageBoxHeight(sid, nh) {
  const fns = fnListOf(selScale, sid);
  if (expandedStages.has(sid) && fns.length) return FN_HEAD + fns.length * FN_H + (fns.length - 1) * FN_GAP + FN_PAD;
  return nh;
}
function layout() {
  const { nw, nh, gapY } = nodeDims(), colGap = IS_SEG ? 24 : IS_POSE ? 32 : 44, padX = 18, topY = 26;
  const cols = IS_SEG ? [BOX_IDS, CLS_IDS, EXTRA_IDS, PROTO_IDS] : IS_POSE ? [BOX_IDS, CLS_IDS, EXTRA_IDS] : [BOX_IDS, CLS_IDS];
  const colX = cols.map((_, c) => padX + c * (nw + colGap));
  const totalW = colX[colX.length - 1] + nw + padX, midCx = totalW / 2;
  const box = {}, inW = Math.max(nw, 224);
  const inCx = IS_SEG ? (colX[0] + colX[2] + nw) / 2 : midCx;
  box.in = { x: inCx - inW / 2, y: topY, w: inW, h: nh, cx: inCx };
  const branchTop = box.in.y + nh + 56;
  const colBot = [];
  cols.forEach((ids, c) => {
    let y = branchTop;
    ids.forEach(id => {
      const h = stageBoxHeight(id, nh);
      box[id] = { x: colX[c], y, w: nw, h, cx: colX[c] + nw / 2 };
      y += h + gapY;
    });
    colBot.push(y - gapY);
  });
  const outY = Math.max(...colBot) + 34, outW = Math.max(nw + 84, 290);
  const outFns = fnListOf(selScale, "out");
  const outH = (expandedStages.has("out") && outFns.length) ? FN_HEAD + outFns.length * FN_H + (outFns.length - 1) * FN_GAP + FN_PAD : 58;
  box.out = { x: midCx - outW / 2, y: outY, w: outW, h: outH, cx: midCx };
  return { box, branchTop, colX, colBot, nw, nh, gapY, W: totalW, H: outY + outH + 22 };
}
function renderDiagram() {
  geo = layout();
  const G = geo, sc = curScale(), cd = clsData(), { stack } = nodeDims();
  let s = `<defs><marker id="ar" viewBox="0 0 8 8" refX="7.5" refY="4" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,0 L8,4 L0,8 z" class="arrow"/></marker></defs>`;
  const cols = IS_SEG
    ? [
      { ids: BOX_IDS, title: `BOX · cv2.${sc.s} (${fmt(sc.boxParams)}p)`, align: "start", tx: G.colX[0] - 6 },
      { ids: CLS_IDS, title: `CLASS · cv3.${sc.s} (${fmt(sc.clsParams)}p)`, align: "middle", tx: G.colX[1] + G.nw / 2 },
      { ids: EXTRA_IDS, title: `MASK 係数 · cv4.${sc.s} (${fmt(sc.maskParams)}p)`, align: "middle", tx: G.colX[2] + G.nw / 2 },
      { ids: PROTO_IDS, title: `${D.isProto26 ? "PROTO26 · P3-P5" : "PROTO · P3共有"} (${fmt(sc.protoParams)}p)`, align: "end", tx: G.colX[3] + G.nw + 6, sharedProto: true },
    ]
    : IS_POSE
      ? [
        { ids: BOX_IDS, title: `BOX 枝 · cv2.${sc.s} (${fmt(sc.boxParams)}p)`, align: "start", tx: G.colX[0] - 6 },
        { ids: CLS_IDS, title: `CLASS 枝 · cv3.${sc.s} (${fmt(sc.clsParams)}p)`, align: "middle", tx: G.colX[1] + G.nw / 2 },
        { ids: EXTRA_IDS, title: `POSE 枝 · cv4.${sc.s} (${fmt(sc.kptParams)}p)`, align: "end", tx: G.colX[2] + G.nw + 6 },
      ]
      : [
        { ids: BOX_IDS, title: `BOX 枝 · cv2.${sc.s} (${fmt(sc.boxParams)}p)`, align: "start", tx: G.colX[0] - 8 },
        { ids: CLS_IDS, title: `CLASS 枝 · cv3.${sc.s} (${fmt(sc.clsParams)}p)`, align: "end", tx: G.colX[1] + G.nw + 8 },
      ];
  const splitY = G.box.in.y + G.box.in.h + 14;
  const line = (a, b) => `<path class="edge" d="M${a.cx},${a.y + a.h} L${b.cx},${b.y - 2}" marker-end="url(#ar)"/>`;
  cols.forEach((col, ci) => {
    const ch = G.colBot[ci] - G.branchTop;
    s += `<rect class="group-box" x="${G.colX[ci] - 10}" y="${G.branchTop - 10}" width="${G.nw + 20}" height="${ch + 20}" rx="9"/>`;
    s += `<text class="col-title" x="${col.tx}" y="${G.branchTop - 15}" text-anchor="${col.align}">${col.title}</text>`;
    const first = G.box[col.ids[0]], last = G.box[col.ids[col.ids.length - 1]];
    if (col.sharedProto && (selScale > 0 || D.isProto26)) {
      const shTxt = D.isProto26 ? `${(D.inNames || ["x16","x19","x22"]).join("+")} (3スケール融合)` : `${(D.inNames || ["x16"])[0]} (P3/8 共有)`;
      s += `<text class="shared-pill" x="${first.cx}" y="${G.box.in.y + G.box.in.h - 4}" text-anchor="middle">${shTxt}</text>`;
      s += `<path class="edge shared" d="M${first.cx},${G.box.in.y + G.box.in.h + 2} L${first.cx},${first.y - 2}" marker-end="url(#ar)"/>`;
    } else {
      s += `<path class="edge" d="M${G.box.in.cx},${G.box.in.y + G.box.in.h} L${G.box.in.cx},${splitY} L${first.cx},${splitY} L${first.cx},${first.y - 2}" marker-end="url(#ar)"/>`;
    }
    for (let k = 0; k < col.ids.length - 1; k++) s += line(G.box[col.ids[k]], G.box[col.ids[k + 1]]);
    const dx = cols.length === 4 ? (ci - 1.5) * 44 : cols.length === 3 ? (ci - 1) * 56 : (ci === 0 ? -42 : 42);
    const tx = G.box.out.cx + dx;
    s += `<path class="edge" d="M${last.cx},${last.y + last.h} L${last.cx},${G.box.out.y - 14} L${tx},${G.box.out.y - 14} L${tx},${G.box.out.y - 2}" marker-end="url(#ar)"/>`;
  });

  for (const sid of D.stageOrder) {
    const st = sc.stages[sid], b = G.box[sid], fns = fnListOf(selScale, sid);
    if (expandedStages.has(sid) && fns.length) {
      const litOuter = selStage === sid && selFn === null ? " lit" : "";
      s += `<g class="fam-${stageFam(sid)}"><rect class="fn-outer${litOuter}" x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" rx="7" data-st="${sid}"/>`;
      s += `<text class="fn-head" x="${b.x + 8}" y="${b.y + 15}" data-st="${sid}">${esc(st.title)}${gran === "onnx" ? ` · ONNX (${fns.length})` : ""}</text>`;
      s += `<text class="fn-close" data-exp-st="${sid}" x="${b.x + b.w - 7}" y="${b.y + 15}" text-anchor="end" title="折りたたむ">⊟</text></g>`;
      const pad = 7, fw = b.w - pad * 2, fx = b.x + pad;
      fns.forEach((fn, k) => {
        const fy = b.y + FN_HEAD + k * (FN_H + FN_GAP), litFn = selStage === sid && selFn === k ? " lit" : "";
        if (k > 0) s += `<path class="edge" d="M${b.cx},${fy - FN_GAP} L${b.cx},${fy - 2}" marker-end="url(#ar)"/>`;
        if (gran === "onnx") {
          const pf = fn.ptFn !== null && fn.ptFn !== undefined ? fnResolved(selScale, sid, fn.ptFn) : null;
          const fam = UFAM[fn.kind] || "structure";
          const ftk = pf ? `fn:${selScale}:${sid}:${fn.ptFn}` : null;
          s += `<g class="node fn-node fam-${fam}${litFn}" data-st="${sid}" data-fn="${k}"><title>${esc(fn.onnxOp + " (" + fn.onnxName + ") — " + fn.lhs + " = " + fn.rhs)}</title>`;
          s += `<rect class="face" x="${fx}" y="${fy}" width="${fw}" height="${FN_H}" rx="${fn.kind === "conv" || fn.kind === "convtranspose" ? 4 : 12}"/>`;
          if (pf && pf.mean) {
            const ts = 24, tx = fx + (5 + ts + 5 + fw - 4) / 2;
            s += `<image data-fn-thumb="${sid}:${fn.ptFn}" x="${fx + 5}" y="${fy + 5}" width="${ts}" height="${ts}" href="${svgThumb[ftk] || pf.mean}" preserveAspectRatio="none"/>`;
            s += `<text class="fn-label" x="${tx}" y="${fy + 14}" text-anchor="middle">${esc(onnxLabel(fn))}</text>`;
            s += `<text class="fn-shape" x="${tx}" y="${fy + 27}" text-anchor="middle">${esc(fn.lhs)} · ${esc(tup(fn.out))}</text></g>`;
          } else {
            const tx = fx + fw / 2;
            s += `<text class="fn-label" x="${tx}" y="${fy + 14}" text-anchor="middle">${esc(onnxLabel(fn))}</text>`;
            s += `<text class="fn-shape" x="${tx}" y="${fy + 27}" text-anchor="middle">${esc(fn.lhs)} · ${esc(tup(fn.out))}</text></g>`;
          }
        } else {
          const fd = fnResolved(selScale, sid, k), ftk = `fn:${selScale}:${sid}:${k}`;
          s += `<g class="node fn-node fam-${fn.fam || "structure"}${litFn}" data-st="${sid}" data-fn="${k}"><title>${esc(fn.op + " — " + fn.code)}</title>`;
          s += `<rect class="face" x="${fx}" y="${fy}" width="${fw}" height="${FN_H}" rx="5"/>`;
          const ts = 24, tx = fx + (5 + ts + 5 + fw - 4) / 2;
          s += `<image data-fn-thumb="${sid}:${k}" x="${fx + 5}" y="${fy + 5}" width="${ts}" height="${ts}" href="${svgThumb[ftk] || fd.mean || BLANK_IMG}" preserveAspectRatio="none"/>`;
          s += `<text class="fn-label" x="${tx}" y="${fy + 14}" text-anchor="middle">${esc(fn.label)}</text>`;
          s += `<text class="fn-shape" x="${tx}" y="${fy + 27}" text-anchor="middle">${esc(tup(fn.outShape))}</text></g>`;
        }
      });
      continue;
    }
    const lit = selStage === sid && selFn === null ? " lit" : "";
    const tk = stageThumbKey(selScale, sid), src = stageMapSrc(selScale, sid);
    const subTxt = `${st.C}ch · ${st.H}×${st.W}${st.params ? ` · ${fmt(st.params)}p` : ""}`;
    const expHint = gran === "onnx" ? `ONNX 演算（${fns.length} 個）に展開` : `PyTorch 関数（${fns.length} 個）に展開`;
    s += `<g class="node fam-${stageFam(sid)}${lit}" data-st="${sid}"><title>${esc(st.title)} (${esc(st.op)})${fns.length ? " — ダブルクリックで " + expHint : ""}</title>`;
    s += `<rect class="face" x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" rx="6"/>`;
    if (fns.length) s += `<text class="exp" data-exp-st="${sid}" x="${b.x + b.w - 6}" y="${b.y + 13}" text-anchor="end" title="${expHint}">⊞</text>`;
    if (stack) {
      s += `<text class="label" x="${b.cx}" y="${b.y + 15}" text-anchor="middle">${esc(st.title)}</text>`;
      s += `<image data-thumb="${sid}" x="${b.cx - thumbSize / 2}" y="${b.y + 21}" width="${thumbSize}" height="${thumbSize}" href="${svgThumb[tk] || src}" preserveAspectRatio="none"/>`;
      s += `<text class="sub-l" x="${b.cx}" y="${b.y + 21 + thumbSize + 15}" text-anchor="middle">${esc(subTxt)}</text>`;
    } else {
      const ty = b.y + (b.h - thumbSize) / 2, tx = b.x + (8 + thumbSize + 6 + b.w - (fns.length ? 16 : 6)) / 2, cy = b.y + b.h / 2;
      s += `<image data-thumb="${sid}" x="${b.x + 8}" y="${ty}" width="${thumbSize}" height="${thumbSize}" href="${svgThumb[tk] || src}" preserveAspectRatio="none"/>`;
      s += `<text class="label" x="${tx}" y="${cy - 4}" text-anchor="middle">${esc(st.title)}</text>`;
      s += `<text class="sub-l" x="${tx}" y="${cy + 12}" text-anchor="middle">${esc(subTxt)}</text>`;
    }
    s += `</g>`;
  }

  const ob = G.box.out, fBoxes = filteredBoxes(), outFns = fnListOf(selScale, "out");
  if (expandedStages.has("out") && outFns.length) {
    const litOuter = selStage === "out" && selFn === null ? " lit" : "";
    s += `<g class="fam-output"><rect class="fn-outer${litOuter}" x="${ob.x}" y="${ob.y}" width="${ob.w}" height="${ob.h}" rx="7" data-st="out"/>`;
    s += `<text class="fn-head" x="${ob.x + 8}" y="${ob.y + 15}" data-st="out">3 スケール結合 · ONNX (${outFns.length})</text>`;
    s += `<text class="fn-close" data-exp-st="out" x="${ob.x + ob.w - 7}" y="${ob.y + 15}" text-anchor="end" title="折りたたむ">⊟</text></g>`;
    const pad = 7, fw = ob.w - pad * 2, fx = ob.x + pad;
    outFns.forEach((fn, k) => {
      const fy = ob.y + FN_HEAD + k * (FN_H + FN_GAP), litFn = selStage === "out" && selFn === k ? " lit" : "";
      const fam = UFAM[fn.kind] || "output";
      if (k > 0) s += `<path class="edge" d="M${ob.cx},${fy - FN_GAP} L${ob.cx},${fy - 2}" marker-end="url(#ar)"/>`;
      s += `<g class="node fn-node fam-${fam}${litFn}" data-st="out" data-fn="${k}"><title>${esc(fn.onnxOp + " (" + fn.onnxName + ") — " + fn.lhs + " = " + fn.rhs)}</title>`;
      s += `<rect class="face" x="${fx}" y="${fy}" width="${fw}" height="${FN_H}" rx="12"/>`;
      s += `<text class="fn-label" x="${fx + fw / 2}" y="${fy + 14}" text-anchor="middle">${esc(onnxLabel(fn))}</text>`;
      s += `<text class="fn-shape" x="${fx + fw / 2}" y="${fy + 27}" text-anchor="middle">${esc(fn.lhs)} · ${esc(tup(fn.out))}</text></g>`;
    });
  } else {
    const outSub = IS_POSE
      ? `(${OUT_SHAPE.join(", ")}) → 人物 ${D.boxes.length} 人 · 17 関節骨格`
      : IS_SEG
        ? `(${OUT_SHAPE.join(", ")}) + 32 masks → ${cd ? `ch${cd.id} ${esc(cd.name)}: ${fBoxes.length}個` : `検出 ${D.boxes.length}個`}`
        : `(${OUT_SHAPE.join(", ")}) → ${cd ? `ch${cd.id} ${esc(cd.name)}: ${fBoxes.length}個` : `検出 ${D.boxes.length}個`}`;
    s += `<g class="node fam-output${selStage === "out" && selFn === null ? " lit" : ""}" data-st="out"><title>3 スケールの出力を結合して NMS${outFns.length ? " — ダブルクリックで ONNX 演算に展開" : ""}</title>`;
    s += `<rect class="face" x="${ob.x}" y="${ob.y}" width="${ob.w}" height="${ob.h}" rx="7"/>`;
    if (outFns.length) s += `<text class="exp" data-exp-st="out" x="${ob.x + ob.w - 6}" y="${ob.y + 13}" text-anchor="end" title="ONNX 演算（${outFns.length} 個）に展開">⊞</text>`;
    s += `<text class="label" x="${ob.cx}" y="${ob.y + 23}" text-anchor="middle">3 スケール結合 → NMS${IS_POSE ? " & 骨格" : IS_SEG ? " & マスク合成" : ""}</text>`;
    s += `<text class="sub-l" x="${ob.cx}" y="${ob.y + 41}" text-anchor="middle">${outSub}</text></g>`;
  }

  const el = $("canvas");
  el.innerHTML = `<svg class="dg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${G.W} ${G.H}">${s}</svg>`;
  fit();
  const expBtn = $("expand-all-fn");
  expBtn.textContent = expandedStages.size ? "⊟ 折りたたむ" : (gran === "onnx" ? "⊞ ONNX 展開" : "⊞ 関数展開");
  expBtn.classList.toggle("active", expandedStages.size > 0);
  for (const btn of $("scale-seg").querySelectorAll("button")) btn.classList.toggle("active", +btn.dataset.scale === selScale);
  const dc = $("diag-cls");
  if (cd) {
    const pfx = IS_POSE ? "kpt" : "ch";
    dc.hidden = false;
    dc.innerHTML = `<span class="det-dot" style="background:${CLS_COLOR(cd.name)}"></span>${pfx}${cd.id} ${esc(cd.name)} ×`;
  } else dc.hidden = true;
  for (const im of el.querySelectorAll("image[data-thumb]")) {
    const sid = im.dataset.thumb, src = stageMapSrc(selScale, sid), tk = stageThumbKey(selScale, sid);
    if (!svgThumb[tk]) colorURL(src).then(u => { if (stageMapSrc(selScale, sid) === src) { svgThumb[tk] = u; im.setAttribute("href", u); } });
  }
  for (const im of el.querySelectorAll("image[data-fn-thumb]")) {
    const [sid, k] = im.dataset.fnThumb.split(":"), fd = fnResolved(selScale, sid, +k), ftk = `fn:${selScale}:${sid}:${k}`;
    if (fd && fd.mean && !svgThumb[ftk]) colorURL(fd.mean).then(u => { svgThumb[ftk] = u; im.setAttribute("href", u); });
  }
}
function fit() {
  const el = $("canvas"), svg = el.querySelector("svg"); if (!svg || !geo) return;
  const avail = Math.max(0, el.offsetWidth - 36);
  zoom = Math.min(1, Math.max(0.55, avail / geo.W));
  svg.setAttribute("width", Math.floor(geo.W * zoom));
  svg.setAttribute("height", Math.floor(geo.H * zoom));
}
new ResizeObserver(() => fit()).observe($("pane-left"));

/* ================= Segment マスク合成パネル ================= */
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
function renderSegSynthPanel() {
  if (!IS_SEG || !D.seg) return "";
  const fBoxes = filteredBoxes();
  const idx = Math.min(selInst, Math.max(0, fBoxes.length - 1)), sb = fBoxes[idx];
  let d = `<div class="sec">インスタンスマスク合成: 32 枚ベースマスク（ProtoNet 160×160）× 32ch マスク係数</div>`;
  if (fBoxes.length > 1) {
    d += `<div class="cls-quick"><span class="lbl">確認する物体:</span>` + fBoxes.slice(0, 8).map((b, bi) => `<button type="button" class="mini${bi === idx ? " active" : ""}" data-inst="${bi}">#${bi + 1} ${esc(b.name)} (${b.conf.toFixed(2)})</button>`).join("") + `</div>`;
  }
  if (sb && sb.mc) {
    d += `<div class="tensors"><div class="tbox dfl">${segCoeffSVG(sb)}</div><div class="tbox"><div class="t">合成＋箱切り抜き (#${idx + 1} ${esc(sb.name)})</div>${canv(`id="fig-seg-one" data-inst="${idx}"`, 160)}</div></div>`;
    const ranked = sb.mc.map((v, k) => ({ k, v, a: Math.abs(v) })).sort((p, q) => q.a - p.a);
    const list = showAllProtos ? D.seg.protos.map(p => ({ k: p.idx, v: sb.mc[p.idx] })) : ranked.slice(0, 8);
    d += `<div class="cls-quick" style="margin-top:6px"><span class="lbl">${showAllProtos ? "全 32 枚のベースマスク（P0–P31）" : "寄与が大きいベースマスク上位 8 枚（|係数| 順）"}:</span><button type="button" class="mini" data-toggle-protos="1">${showAllProtos ? "上位 8 枚に戻す" : "全 32 枚を見る"}</button></div>`;
    d += `<div class="proto-grid">` + list.map(p => `<div class="tbox"><div class="t">P${p.k} (${p.v >= 0 ? "+" : ""}${p.v.toFixed(2)})</div>${canv(`data-proto="${p.k}"`, 58)}</div>`).join("") + `</div>`;
  } else {
    d += `<div class="formula" style="margin-bottom:4px">このクラスは確信度 0.25 以上の検出なし（参考: ProtoNet ベースマスク先頭 8 枚）。</div>`;
    d += `<div class="proto-grid">` + D.seg.protos.slice(0, 8).map(p => `<div class="tbox"><div class="t">P${p.idx}</div>${canv(`data-proto="${p.idx}"`, 58)}</div>`).join("") + `</div>`;
  }
  return d;
}

/* ================= Pose 人物骨格 & 17 関節バー ================= */
function renderPosePersonPanel() {
  const fBoxes = filteredBoxes();
  if (!IS_POSE || !D.pose || !fBoxes.length) return "";
  const idx = Math.min(selInst, fBoxes.length - 1), pb = fBoxes[idx], kNames = D.pose.kptNames;
  let d = `<div class="sec">検出人物ごとの 17 キーポイント骨格（${fBoxes.length} 人）</div>`;
  if (fBoxes.length > 1) {
    d += `<div class="cls-quick"><span class="lbl">確認する人物:</span>` + fBoxes.map((b, bi) => {
      const vis = (b.kpts || []).filter(k => k[2] >= 0.25).length;
      return `<button type="button" class="mini${bi === idx ? " active" : ""}" data-inst="${bi}">Person #${bi + 1} (${b.conf.toFixed(2)} · ${vis}/17点)</button>`;
    }).join("") + `</div>`;
  }
  d += `<div class="tensors"><div class="tbox"><div class="t">Person #${idx + 1} の骨格${selCls !== null ? `（強調: ${esc(PICK_NAMES[selCls])}）` : ""}</div>${canv(`id="fig-pose-one" data-inst="${idx}"`, 168)}</div>`;
  d += `<div class="kpt-grid" style="flex:1;min-width:240px">` + pb.kpts.map((kp, ki) => {
    const pct = Math.round(kp[2] * 100), col = ki < 5 ? "#38bdf8" : ki < 11 ? "#f59e0b" : "#ec4899";
    return `<div class="kpt-row${kp[2] < 0.25 ? " low" : ""}${selCls === ki ? " active" : ""}" data-set-cls="${selCls === ki ? "" : ki}" title="クリックで ${ki}:${kNames[ki]} にフォーカス (${kp[0]}, ${kp[1]}) conf=${kp[2].toFixed(3)}"><span class="kn">${ki}:${kNames[ki]}</span><span class="kb"><i style="width:${pct}%;background:${col}"></i></span><span class="kv">${kp[2].toFixed(2)}</span></div>`;
  }).join("") + `</div></div>`;
  return d;
}

/* ================= 右ペイン: 値・全層一覧・3 スケール比較 ================= */
function renderValues() {
  const body = $("val-body");
  $("mode-sel").classList.toggle("active", mode === "sel");
  $("mode-branch").classList.toggle("active", mode === "branch");
  $("mode-matrix").classList.toggle("active", mode === "matrix");
  if (mode === "branch") return renderBranchAll(body);
  if (mode === "matrix") return renderMatrix(body);

  const sc = curScale(), cd = clsData(), fBoxes = filteredBoxes(), isOut = selStage === "out";
  const cardTitle = cd
    ? (IS_POSE ? `入力 · 関節 ${cd.id}:${esc(cd.name)}（検出 ${cd.count}/${D.boxes.length}人）` : `入力 · ch${cd.id} ${esc(cd.name)}（${fBoxes.length ? fBoxes.length + "個" : fmtScore(cd.maxscore)}）`)
    : `入力画像 + 検出結果${IS_POSE ? "（骨格）" : IS_SEG ? "（マスク）" : ""}`;
  const branchInfo = IS_SEG
    ? `Box ${fmt(sc.boxParams)}p / Cls ${fmt(sc.clsParams)}p / Mask ${fmt(sc.maskParams)}p / Proto ${fmt(sc.protoParams)}p`
    : IS_POSE
      ? `Box ${fmt(sc.boxParams)}p / Cls ${fmt(sc.clsParams)}p / Pose ${fmt(sc.kptParams)}p`
      : `Box 枝 ${fmt(sc.boxParams)}p / Class 枝 ${fmt(sc.clsParams)}p`;
  const card = `<div class="input-card"><div class="card-head"><span class="card-title">${cardTitle}</span><span class="card-shape">${sc.name}</span></div>
    <canvas id="in-canvas" width="640" height="640"></canvas>
    <div class="mini-row"><button type="button" class="mini${showHeat && !isOut ? "" : " active"}" data-heat="0">入力と検出</button>${!isOut ? `<button type="button" class="mini${showHeat ? " active" : ""}" data-heat="1">${selFn !== null ? "この関数の反応を重ねる" : "この層の反応を重ねる"}</button>` : ""}</div>
    <div class="tip">${esc(D.source)} · 元 ${D.orig[0]}×${D.orig[1]}<br>${sc.name} (${sc.H}×${sc.W} · ${sc.role})<br>${branchInfo}</div></div>`;
  const detailHtml = selFn !== null
    ? (gran === "onnx" && onnxListOf(selScale, selStage)[selFn]
      ? onnxFnDetail(sc, selStage, selFn)
      : (!isOut && fnResolved(selScale, selStage, selFn) ? fnDetail(sc, selStage, selFn) : (isOut ? outDetail() : stageDetail(sc, selStage))))
    : (isOut ? outDetail() : stageDetail(sc, selStage));
  body.innerHTML = `<div class="val-layout">${card}<div class="detail">${detailHtml}</div></div>`;
  fillValues();
}

function renderFnStrip(sc, sid) {
  const fns = fnListOf(selScale, sid);
  if (!fns.length) return "";
  const isExp = expandedStages.has(sid);
  if (gran === "onnx") {
    const chips = fns.map((u, k) => `<button type="button" class="fn-chip fam-${UFAM[u.kind] || "structure"}${selFn === k ? " active" : ""}" data-pick-fn="${k}" title="${esc(u.onnxName + " · " + u.lhs + " = " + u.rhs)}">${k + 1}. ${esc(onnxLabel(u))}</button>`).join(`<span class="arr">→</span>`);
    return `<div class="fn-strip"><span class="lbl">ONNX 演算 (${fns.length} · ${esc(HEAD_ONNX.file)}):</span>${chips}<button type="button" class="act-btn" data-exp-st="${sid}" style="margin-left:auto">${isExp ? "⊟ 左図を折りたたむ" : "⊞ 左図で展開"}</button></div>`;
  }
  const chips = fns.map((fn, k) => `<button type="button" class="fn-chip fam-${fn.fam || "structure"}${selFn === k ? " active" : ""}" data-pick-fn="${k}" title="${esc(fn.code)}">${k + 1}. ${esc(fn.label)}</button>`).join(`<span class="arr">→</span>`);
  return `<div class="fn-strip"><span class="lbl">PyTorch 関数 (${fns.length}):</span>${chips}<button type="button" class="act-btn" data-exp-st="${sid}" style="margin-left:auto">${isExp ? "⊟ 左図を折りたたむ" : "⊞ 左図で展開"}</button></div>`;
}

function onnxFnDetail(sc, sid, k) {
  const ops = onnxListOf(selScale, sid), u = ops[k];
  const st = sid === "out" ? null : sc.stages[sid];
  const title = sid === "out" ? "3 スケール結合" : st.title;
  const fam = UFAM[u.kind] || "structure";
  let d = `<div class="hdr fam-${fam}"><span class="badge">${sid === "out" ? HEAD_NAME : `${sc.name} · ${esc(title)}`} → ${esc(u.onnxOp)}</span><span class="spec">${esc(onnxLabel(u))}</span><button type="button" class="act-btn" data-fn-back="1">↑ ${esc(title)} 全体に戻る</button></div>`;
  d += renderFnStrip(sc, sid);
  d += `<div class="onnx-path">${esc(u.onnxName)}${u.shared && !sid.startsWith("proto_") && sid !== "out" ? " · （3 スケール結合後の共有演算）" : ""}</div>`;
  d += `<div class="codeline">${hl(`${u.lhs} = ${u.rhs}`)}</div>`;
  d += `<div class="formula">出力 ${tup(u.out)}${u.params ? ` · ${fmt(u.params)} params` : ""} · L${HEAD_ONNX.layer} (${esc(HEAD_ONNX.file)} ノード #${u.u})</div>`;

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
  d += `</table>`;

  const fd = (sid !== "out" && u.ptFn !== null && u.ptFn !== undefined) ? fnResolved(selScale, sid, u.ptFn) : null;
  if (fd) {
    d += `<div class="sec">対応する PyTorch 出力（${esc(fd.op)}）${tup(fd.outShape)}</div>`;
    d += `<div class="codeline">${hl(fd.code)}</div>`;
    d += `<div class="tensors">`;
    d += `<div class="tbox"><div class="t">${esc(fd.op)} 出力マップ</div>${canv(`data-fn-main="1"`, 136)}</div>`;
    d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-fn-ov="1"`, 136)}</div>`;
    if (fd.stats) d += `<div class="tbox dfl">${histSVG(fd.stats, "値の分布（橙線 = 0）")}</div>`;
    (fd.ch || []).forEach((c, ci) => { d += `<div class="tbox"><div class="t">ch ${c.idx}</div>${canv(`data-fn-ch="${ci}"`, 84)}</div>`; });
    d += `</div>`;
  }

  if (ops.length > 1) {
    d += `<div class="sec">${esc(title)} 内の全 ONNX 原始演算一覧（行クリックで切替）</div>`;
    d += `<table class="fn-tbl"><thead><tr><th>#</th><th>ONNX Op</th><th>ノード名</th><th>出力 shape</th><th>params</th></tr></thead><tbody>`;
    ops.forEach((o, oi) => {
      d += `<tr class="fn-row${oi === k ? " active" : ""}" data-pick-fn="${oi}"><td>${oi + 1}</td><td><b>${esc(onnxLabel(o))}</b></td><td>${esc(o.onnxName)}</td><td>${esc(tup(o.out))}</td><td>${o.params ? fmt(o.params) : "0"}</td></tr>`;
    });
    d += `</tbody></table>`;
  }
  return d;
}

function fnDetail(sc, sid, k) {
  const st = sc.stages[sid], fd = fnResolved(selScale, sid, k), fns = st.funcs || [];
  let d = `<div class="hdr fam-${fd.fam || "structure"}"><span class="badge">${sc.name} · ${esc(st.title)} → ${esc(fd.op)}</span><span class="spec">${esc(fd.mod)}</span><button type="button" class="act-btn" data-fn-back="1">↑ ${esc(st.title)} 全体に戻る</button></div>`;
  d += renderFnStrip(sc, sid);
  d += `<div class="formula">モジュール: ${esc(fd.path)}${fd.weights ? ` · ${esc(fd.weights)}` : ""} · ${tup(fd.inShape)} → ${tup(fd.outShape)}${fd.params ? ` · ${fmt(fd.params)} params` : ""}</div>`;
  d += `<div class="codeline">${hl(fd.code)}</div>`;
  d += `<p class="desc">${esc(fd.desc)}</p>`;
  d += `<div class="sec">${esc(fd.op)} の実際の出力 ${tup(fd.outShape)}（クリックで他の関数ステップと比較）</div><div class="tensors">`;
  d += `<div class="tbox"><div class="t">${esc(fd.op)} 出力マップ</div>${canv(`data-fn-main="1"`, 136)}</div>`;
  d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-fn-ov="1"`, 136)}</div>`;
  if (fd.stats) d += `<div class="tbox dfl">${histSVG(fd.stats, "この関数出力の値の分布（橙線 = 0）")}</div>`;
  (fd.ch || []).forEach((c, ci) => { d += `<div class="tbox"><div class="t">ch ${c.idx}</div>${canv(`data-fn-ch="${ci}"`, 84)}</div>`; });
  d += `</div>`;
  if (fns.length > 1) {
    d += `<div class="sec">${esc(st.title)} 内の全 PyTorch 関数ステップ比較（行クリックで切替）</div>`;
    d += `<table class="fn-tbl"><thead><tr><th>#</th><th>PyTorch 関数</th><th>入力 → 出力</th><th>params</th><th>min / mean / max (std)</th></tr></thead><tbody>`;
    fns.forEach((f, fi) => {
      const r = fnResolved(selScale, sid, fi), stt = r.stats;
      const stTxt = stt ? `${stt.min} / ${stt.mean} / ${stt.max} (${stt.std})` : "-";
      d += `<tr class="fn-row${fi === k ? " active" : ""}" data-pick-fn="${fi}"><td>${fi + 1}</td><td><b>${esc(f.label)}</b></td><td>${tup(f.inShape)} → ${tup(f.outShape)}</td><td>${f.params ? fmt(f.params) : "0"}</td><td>${stTxt}</td></tr>`;
    });
    d += `</tbody></table>`;
  }
  return d;
}

function stageDetail(sc, sid) {
  const st = sc.stages[sid], cd = clsData(), csc = cd ? cd.scales[selScale] : null;
  let d = `<div class="hdr fam-${stageFam(sid)}"><span class="badge">${sc.name} · ${esc(st.title)}</span><span class="spec">${esc(st.op)}</span></div>`;
  d += `<div class="formula">モジュール: ${esc(st.path)} · 出力 (1,${st.C},${st.H},${st.W})${st.params ? ` · ${fmt(st.params)} params` : ""}</div>`;
  d += `<div class="codeline">${hl(st.code)}</div>`;
  d += `<p class="desc">${esc(st.desc)}</p>`;
  d += renderFnStrip(sc, sid);

  // ---- Pose Head: Kpts Decode (17 関節) ----
  if (IS_POSE && sid === "kpt") {
    d += renderQuickBar();
    if (cd) {
      d += `<div class="sec">関節 ${cd.id}「${esc(cd.name)}」の予測マップ（dx / dy / 可視確信度 sigmoid）· ${sc.name} (${sc.H}×${sc.W})</div><div class="tensors">`;
      d += `<div class="tbox"><div class="t">可視確信度 (person 重み付) · 最大 ${fmtScore(csc.kptMaxVis)}</div>${canv(`data-st-main="1"`, 136)}</div>`;
      d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-st-ov="1"`, 136)}</div>`;
      d += `<div class="tbox"><div class="t">dx (x オフセット · ch ${cd.id * 3})</div>${canv(`data-kpt-comp="dx"`, 116)}</div>`;
      d += `<div class="tbox"><div class="t">dy (y オフセット · ch ${cd.id * 3 + 1})</div>${canv(`data-kpt-comp="dy"`, 116)}</div>`;
      d += `<div class="tbox dfl">${histSVG(csc.visProbStats, `可視確信度 sigmoid(ch ${cd.id * 3 + 2}) の分布`)}</div></div>`;
      d += `<div class="formula">各マスが <code>(dx*2 + anchor_x - 0.5) * ${sc.stride}</code>, <code>(dy*2 + anchor_y - 0.5) * ${sc.stride}</code> で「${esc(cd.name)}」の位置を指し、<code>sigmoid(vis)</code> で見えている確信度を出す。</div>`;
    } else {
      d += `<div class="sec">全 17 関節の可視確信度マップ（クリックでその関節を詳しく見る）· ${sc.name}</div><div class="kpt-map-grid">`;
      st.kptMaps.forEach(km => {
        d += `<div class="kpt-map-card" data-set-cls="${km.id}" title="クリックで ${km.id}:${km.name} を選択 (最大 ${km.maxscore})"><div class="t">${km.id}:${esc(km.name)}</div>${canv(`data-kpt-grid="${km.id}"`, 60)}<div class="s">最大 ${fmtScore(km.maxscore)}</div></div>`;
      });
      d += `</div>`;
    }
    d += renderPosePersonPanel();
    return d;
  }

  // ---- Class 枝 最終ロジット / Sigmoid ----
  if (sid === "cv3_2" || sid === "sig") {
    d += renderQuickBar();
    if (!IS_POSE && cd) {
      const isSig = sid === "sig", stats = isSig ? csc.sigStats : csc.logitStats;
      d += `<div class="sec">クラス ch ${cd.id}「${esc(cd.name)}」の${isSig ? "確信度（sigmoid 後）" : "生ロジット（sigmoid 前）"} · ${sc.name} (${sc.H}×${sc.W})</div><div class="tensors">`;
      d += `<div class="tbox"><div class="t">ch ${cd.id} ${esc(cd.name)} · 最大 ${fmtScore(csc.maxscore)}</div>${canv(`data-st-main="1"`, 152)}</div>`;
      d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-st-ov="1"`, 152)}</div>`;
      d += `<div class="tbox dfl">${histSVG(stats, isSig ? "確信度の分布（0〜1）" : "生ロジットの分布（橙線 = 0）")}</div></div>`;
      d += `<div class="formula">${isSig ? "3 スケール（P3/P4/P5）共通の明るさ基準で表示。0.25 以上が NMS 候補になる。" : "正の値ほどそのクラスらしさが強く、sigmoid(0)=0.5。背景の多くは -5〜-12 付近の負の値になる。"}</div>`;
      return d;
    }
  }

  // ---- クラス or 関節選択時の HiResCAM / 勾配寄与 ----
  if (cd && CAM_STAGES.has(sid)) {
    const camObj = csc.cams[sid], isBox = sid.startsWith("cv2"), isProto = sid.startsWith("proto_"), isMask = IS_SEG && sid.startsWith("cv4"), isKpt = IS_POSE && (sid.startsWith("cv4") || sid === "in");
    d += renderQuickBar();
    if (sid === "cv2_2") d += REG_MAX === 1
      ? `<div class="note">4 チャンネルの内訳（DFL なし）: <code>ch 0</code>=左 (l)、<code>ch 1</code>=上 (t)、<code>ch 2</code>=右 (r)、<code>ch 3</code>=下 (b) の距離（グリッド単位）を直接出力します。</div>`
      : `<div class="note">64 チャンネルの内訳: <code>ch 0–15</code> が左辺、<code>ch 16–31</code> が上辺、<code>ch 32–47</code> が右辺、<code>ch 48–63</code> が下辺の 16 段階ビンに対応します。</div>`;
    if (IS_POSE && sid === "cv4_2") d += `<div class="note">51 チャンネルの内訳: 関節 <code>k</code>（0〜16）に対し <code>ch 3k</code>=dx、<code>ch 3k+1</code>=dy、<code>ch 3k+2</code>=可視性ロジット。現在選択中「${cd.id}:${esc(cd.name)}」は <code>ch ${cd.id * 3}–${cd.id * 3 + 2}</code> です。</div>`;
    const subj = IS_POSE ? (isKpt ? `関節 ${cd.id}「${esc(cd.name)}」` : "person（人物）") : `ch ${cd.id}「${esc(cd.name)}」`;
    const methodLbl = isBox ? "cv2 内 Box 勾配寄与" : isProto ? "ProtoNet 内マスク合成 HiResCAM" : isMask ? "cv4 内マスク係数勾配寄与" : isKpt ? "cv4 内 キーポイント HiResCAM" : "cv3 内 HiResCAM";
    d += `<div class="sec">${isProto ? "P3 共有" : sc.name} · ${subj}に対する寄与（${methodLbl}）</div>`;
    if (camObj && camObj.cam) {
      d += `<div class="tensors"><div class="tbox"><div class="t">${subj} 寄与マップ</div>${canv(`data-st-main="1"`, 144)}</div>`;
      d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-st-ov="1"`, 144)}</div>`;
      if (IS_POSE && sid === "cv4_2") {
        d += `<div class="tbox"><div class="t">dx (ch ${cd.id * 3})</div>${canv(`data-kpt-comp="dx"`, 96)}</div>`;
        d += `<div class="tbox"><div class="t">dy (ch ${cd.id * 3 + 1})</div>${canv(`data-kpt-comp="dy"`, 96)}</div>`;
        d += `<div class="tbox"><div class="t">vis logit (ch ${cd.id * 3 + 2})</div>${canv(`data-kpt-comp="vis"`, 96)}</div>`;
      }
      const noImg = [];
      camObj.ch.forEach((c, k) => {
        const pct = c.share ? ` · ${Math.max(1, Math.round(c.share * 100))}%` : "";
        if (c.img) d += `<div class="tbox"><div class="t">ch ${c.idx}${pct}</div>${canv(`data-cam-ch="${k}"`, 84)}</div>`;
        else noImg.push(`ch ${c.idx}${pct}`);
      });
      d += `</div>`;
      if (noImg.length) d += `<div class="ch-list"><span class="formula" style="align-self:center">寄与上位チャンネル:</span>${noImg.map(t => `<span class="ch-tag">${esc(t)}</span>`).join("")}</div>`;
      const infoTxt = isBox ? csc.boxInfo : isProto ? csc.protoInfo : isMask ? csc.maskInfo : isKpt ? csc.kptInfo : csc.targetInfo;
      d += `<div class="formula">${esc(infoTxt)}。</div>`;
    } else d += `<div class="note">この層からの寄与は 0 でした。</div>`;
    if (IS_SEG && (sid === "proto_cv3" || sid === "cv4_2")) d += renderSegSynthPanel();
    return d;
  }

  // ---- DFL / 直接回帰 ----
  if (sid === "dfl") {
    const firstKey = Object.keys(D.classes)[0];
    const f = cd ? csc.dfl : D.classes[String(IS_POSE ? firstKey : (D.boxes[0]?.cls ?? 0))].scales[selScale].dfl;
    const sides = cd ? csc.dflSides : st.sides;
    d += renderQuickBar();
    d += `<div class="sec">${cd && !IS_POSE ? `ch ${cd.id}「${esc(cd.name)}」の領域に絞った 4 辺の距離マップ（グリッド単位 · ×${sc.stride} でピクセル）` : `各マスが予測する 4 辺の距離マップ（グリッド単位 · ×${sc.stride} でピクセル）`}</div><div class="tensors">`;
    sides.forEach((sd, k) => { d += `<div class="tbox"><div class="t">${cd && !IS_POSE ? esc(sd.name) : `${esc(sd.name)} · 平均 ${sd.mean} / 最大 ${sd.max}`}</div>${canv(`data-dfl-side="${k}"`, 112)}</div>`; });
    const dflSec = f.probs
      ? `代表アンカーの DFL ${REG_MAX} 段階分布（${esc(f.cls)} · ${sc.name} のマス (${f.gx}, ${f.gy}) · 確信度 ${fmtScore(f.score)}）`
      : `代表アンカーの 4 辺直接予測値（DFL なし, reg_max=1 · ${esc(f.cls)} · ${sc.name} のマス (${f.gx}, ${f.gy}) · 確信度 ${fmtScore(f.score)}）`;
    const figLbl = f.probs ? `期待値 × ${f.stride} = 中心からの距離` : `予測値 × ${f.stride} = 中心からの距離`;
    d += `</div><div class="sec">${dflSec}</div>`;
    d += `<div class="tensors"><div class="tbox dfl">${dflSVG(f)}</div><div class="tbox"><div class="t">${figLbl}</div>${canv(`id="fig-dfl"`, 176)}</div></div>`;
    return d;
  }

  // ---- デフォルト（全チャンネル表示）----
  if (IS_SEG && sid === "proto_cv3") {
    d += renderQuickBar();
    d += renderSegSynthPanel();
    return d;
  }
  if (sid === "cv2_2") d += REG_MAX === 1
    ? `<div class="note">4 チャンネルの内訳（DFL なし）: <code>ch 0</code>=左 (l)、<code>ch 1</code>=上 (t)、<code>ch 2</code>=右 (r)、<code>ch 3</code>=下 (b) の距離（グリッド単位）を直接出力します。</div>`
    : `<div class="note">64 チャンネルの内訳: <code>ch 0–15</code> が左辺、<code>ch 16–31</code> が上辺、<code>ch 32–47</code> が右辺、<code>ch 48–63</code> が下辺の 16 段階ビンに対応します。</div>`;
  if (IS_POSE && sid === "cv4_2") {
    d += renderQuickBar();
    d += `<div class="note">51 チャンネルの内訳: COCO 17 関節 × 3（<code>ch 3k</code>=dx オフセット、<code>ch 3k+1</code>=dy オフセット、<code>ch 3k+2</code>=可視性ロジット）。上のバーから関節を選ぶとその関節専用の寄与と dx/dy/vis マップを見られます。</div>`;
  } else if (sid.startsWith("cv4") || sid.startsWith("proto_")) {
    d += renderQuickBar();
  }
  const mainLabel = sid === "sig" ? (IS_POSE ? "person 確信度 (1ch)" : "80ch 最大確信度") : sid === "cv3_2" ? (IS_POSE ? "person 生ロジット (1ch)" : "80ch 平均ロジット") : `全 ${st.C}ch の |値| 平均`;
  d += `<div class="sec">${sid.startsWith("proto_") ? "P3 共有" : sc.name} · ${esc(st.title)} の実際の出力 (1,${st.C},${st.H},${st.W})</div><div class="tensors">`;
  d += `<div class="tbox"><div class="t">${mainLabel}</div>${canv(`data-st-main="1"`, 136)}</div>`;
  d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-st-ov="1"`, 136)}</div>`;
  d += `<div class="tbox dfl">${histSVG(st.stats)}</div>`;
  st.ch.forEach((c, k) => {
    const chLbl = IS_POSE && sid === "cv4_2" ? `ch ${c.idx} (${PICK_NAMES[Math.floor(c.idx / 3)]} ${["dx", "dy", "vis"][c.idx % 3]})` : `ch ${c.idx}`;
    d += `<div class="tbox"><div class="t">${esc(chLbl)}</div>${canv(`data-ch="${k}"`, 84)}</div>`;
  });
  d += `</div><div class="formula">標準偏差が大きい上位 ${st.ch.length} チャンネルを表示。明るいほど値が大きい。</div>`;
  if (IS_SEG && sid === "cv4_2") d += renderSegSynthPanel();
  return d;
}

function outDetail() {
  const cd = clsData(), fCands = filteredCands(), fBoxes = filteredBoxes(), f = cd ? cd.dfl : D.dfl;
  let d = `<div class="hdr fam-output"><span class="badge">${HEAD_NAME} 最終出力 &amp; NMS</span><span class="spec">(${OUT_SHAPE.join(", ")})</span></div>`;
  d += `<div class="formula">${HEAD_NAME} 全体パラメータ: ${fmt(D.detectParams)} · ONNX ${HEAD_ONNX.total} ops (${esc(HEAD_ONNX.file)}) · P3 (6400) + P4 (1600) + P5 (400) = 8400 アンカー</div>`;
  d += renderFnStrip(curScale(), "out");
  d += renderQuickBar();
  d += `<div class="sec">${IS_POSE ? "person 確信度（解像度ごと）" : (cd ? `ch ${cd.id}「${esc(cd.name)}」の確信度（3 スケール共通基準）` : "全 80 クラスの最大確信度（解像度ごと）")}</div><div class="tensors">`;
  D.scales.forEach((sc, s) => { d += `<div class="tbox"><div class="t">${sc.name} · ${sc.H}×${sc.W} · 最大 ${fmtScore(cd ? cd.scales[s].maxscore : sc.maxscore)}</div>${canv(`data-out-lv="${s}"`, 148)}</div>`; });
  d += `</div><div class="sec">NMS${!IS_POSE && cd ? `（ch ${cd.id}: ${esc(cd.name)}）` : ""}: 候補 ${fCands.length} 個 → 最終検出 ${fBoxes.length} 個${IS_POSE ? "（+ 17 関節骨格）" : IS_SEG ? "（+ マスク）" : ""}</div><div class="tensors">`;
  d += `<div class="tbox"><div class="t">候補 ${fCands.length} 個</div>${canv(`id="fig-cand"`, 172)}</div><div class="tbox"><div class="t">NMS 後 ${fBoxes.length} 個</div>${canv(`id="fig-final"`, 172)}</div>`;
  const listHtml = fBoxes.length
    ? fBoxes.slice(0, 12).map((b, bi) => IS_POSE
      ? `<div class="det-item${selInst === bi ? " active" : ""}" data-inst="${bi}"><span class="det-dot" style="background:${CLS_COLOR(b.name)}"></span>Person #${bi + 1} <b>${b.conf.toFixed(3)}</b><span style="color:var(--muted)">${(b.kpts || []).filter(k => k[2] >= 0.25).length}/17点 [${b.xyxy.map(Math.round).join(", ")}]</span></div>`
      : `<div class="det-item${selCls === b.cls ? " active" : ""}" data-pick-cls="${b.cls}"><span class="det-dot" style="background:${CLS_COLOR(b.name)}"></span>ch${b.cls} ${esc(b.name)} <b>${b.conf.toFixed(3)}</b><span style="color:var(--muted)">[${b.xyxy.map(Math.round).join(", ")}]</span></div>`).join("")
    : `<div class="formula">${cd ? `ch ${cd.id}「${esc(cd.name)}」は確信度 0.25 以上の検出なし（最大 ${fmtScore(cd.maxscore)}）` : "検出なし"}</div>`;
  d += `<div class="det-list" style="flex:1;min-width:190px">${listHtml}</div></div>`;
  if (IS_SEG) d += renderSegSynthPanel();
  if (IS_POSE) d += renderPosePersonPanel();
  const outBoxHdr = f.probs
    ? `最良アンカーの DFL（${esc(f.cls)} · 確信度 ${fmtScore(f.score)} · P${f.level + 3}/${f.stride} マス (${f.gx}, ${f.gy})）`
    : `最良アンカーの直接回帰（DFL なし, reg_max=1 · ${esc(f.cls)} · 確信度 ${fmtScore(f.score)} · P${f.level + 3}/${f.stride} マス (${f.gx}, ${f.gy})）`;
  const outFigLbl = f.probs ? `期待値 × ${f.stride} = 中心からの距離` : `予測値 × ${f.stride} = 中心からの距離`;
  d += `<div class="sec">${outBoxHdr}</div>`;
  d += `<div class="tensors"><div class="tbox dfl">${dflSVG(f)}</div><div class="tbox"><div class="t">${outFigLbl}</div>${canv(`id="fig-dfl"`, 172)}</div></div>`;
  return d;
}

function renderBranchAll(body) {
  const sc = curScale(), cd = clsData();
  const cardOf = sid => {
    const st = sc.stages[sid];
    return `<div class="card fam-${stageFam(sid)}${selStage === sid ? " active" : ""}" data-jump="${selScale},${sid}"><div class="h"><b>${esc(st.title)}</b></div><canvas data-all-st="${selScale},${sid}"></canvas><div class="s">${st.C}ch · ${st.H}×${st.W}</div></div>`;
  };
  const hasDw = CLS_IDS.includes("cv3_0_0");
  let html = `<div class="formula" style="margin-bottom:10px">${sc.name}（${sc.role}）の ${HEAD_NAME} 全中間層${cd ? ` · 選択中: ${IS_POSE ? "kpt" : "ch"}${cd.id} ${esc(cd.name)}` : ""}。クリックで詳細を見る。</div>`;
  html += `<div class="branch-sec"><div class="sec">入力（PAN 出力）</div><div class="branch-grid">${cardOf("in")}</div></div>`;
  html += `<div class="branch-sec"><div class="sec">BOX 枝 · cv2.${sc.s}（${REG_MAX === 1 ? "3×3 Conv ×2 → 1×1 Conv 4ch 直接距離" : "3×3 Conv ×2 → 1×1 Conv 64ch → DFL"}）</div><div class="branch-grid">${BOX_IDS.map(cardOf).join("")}</div></div>`;
  html += `<div class="branch-sec"><div class="sec">CLASS 枝 · cv3.${sc.s}（${hasDw ? "DWConv 3×3 + PWConv 1×1 ×2" : "標準 3×3 Conv ×2"} → 1×1 Conv ${IS_POSE ? "1ch person" : "80ch"} → Sigmoid）</div><div class="branch-grid">${CLS_IDS.map(cardOf).join("")}</div></div>`;
  if (IS_POSE) html += `<div class="branch-sec"><div class="sec">POSE 枝 · cv4.${sc.s}（3×3 Conv ×2 → 1×1 Conv 51ch → Kpts Decode 17 関節）</div><div class="branch-grid">${EXTRA_IDS.map(cardOf).join("")}</div></div>`;
  if (IS_SEG) {
    html += `<div class="branch-sec"><div class="sec">MASK 係数枝 · cv4.${sc.s}（3×3 Conv ×2 → 1×1 Conv 32ch マスク係数）</div><div class="branch-grid">${EXTRA_IDS.map(cardOf).join("")}</div></div>`;
    html += `<div class="branch-sec"><div class="sec">PROTO 枝 · proto（P3 x16 共有 · Conv 3×3 → ConvT 2×2 ↑2 → Conv 3×3 → 32 ベースマスク 160×160）</div><div class="branch-grid">${PROTO_IDS.map(cardOf).join("")}</div></div>`;
  }
  body.innerHTML = html;
  for (const c of body.querySelectorAll("canvas[data-all-st]")) { const [s, sid] = c.dataset.allSt.split(","); colorized(stageMapSrc(+s, sid), c); }
}

const IN_LABEL = (D.inNames || ["x16", "x19", "x22"]).join(" / ");
const MAT_SUB = {
  in: `入力 · PAN 出力 (${IN_LABEL})`,
  cv2_0: REG_MAX === 1 ? "BOX 枝 · Conv(C_in→16, k=3)" : "BOX 枝 · Conv(C_in→64, k=3)",
  cv2_1: REG_MAX === 1 ? "BOX 枝 · Conv(16→16, k=3)" : "BOX 枝 · Conv(64→64, k=3)",
  cv2_2: REG_MAX === 1 ? "BOX 枝 · Conv2d(16→4 直接距離)" : "BOX 枝 · Conv2d(64→64, k=1)",
  dfl: REG_MAX === 1 ? "BOX 枝 · DFLなし → 4辺距離" : "BOX 枝 · softmax(16) → 4辺距離",
  cv3_0: "CLASS 枝 · Conv(C_in→80, k=3)", cv3_1: "CLASS 枝 · Conv(80→80, k=3)",
  cv3_0_0: "CLASS 枝 · DWConv(C_in, k=3)", cv3_0_1: IS_POSE ? "CLASS 枝 · PWConv(C_in→64, k=1)" : "CLASS 枝 · PWConv(C_in→80, k=1)",
  cv3_1_0: IS_POSE ? "CLASS 枝 · DWConv(64, k=3)" : "CLASS 枝 · DWConv(80, k=3)", cv3_1_1: IS_POSE ? "CLASS 枝 · PWConv(64→64, k=1)" : "CLASS 枝 · PWConv(80→80, k=1)",
  cv3_2: IS_POSE ? "CLASS 枝 · Conv2d(64→1 logit)" : "CLASS 枝 · Conv2d(80→80 logits)", sig: IS_POSE ? "CLASS 枝 · sigmoid → person 確信度" : "CLASS 枝 · sigmoid → 80ch 確信度",
  cv4_0: IS_SEG ? "MASK 枝 · Conv(C_in→32, k=3)" : "POSE 枝 · Conv(C_in→51, k=3)",
  cv4_1: IS_SEG ? "MASK 枝 · Conv(32→32, k=3)" : "POSE 枝 · Conv(51→51, k=3)",
  cv4_2: IS_SEG ? "MASK 枝 · Conv2d(32→32 係数)" : "POSE 枝 · Conv2d(51→51 = 17×3)",
  kpt: "POSE 枝 · 17 関節座標 & 可視確信度",
  proto_fuse: "PROTO26 · P3+P4+P5 融合 (80×80)",
  proto_cv1: "PROTO (共有) · Conv(64→64, 80×80)", proto_up: "PROTO (共有) · ConvT 2×2 (→160×160)",
  proto_cv2: "PROTO (共有) · Conv(64→64, 160×160)", proto_cv3: "PROTO (共有) · 32 ベースマスク",
};
function renderMatrix(body) {
  const cd = clsData();
  let html = `<div class="formula" style="margin-bottom:8px">全 3 スケール（P3/8・P4/16・P5/32）の ${HEAD_NAME} 中間層を横並び比較${cd ? `（${IS_POSE ? "関節" : "クラス"}: ${cd.id}:${esc(cd.name)}）` : ""}。セルをクリックでそのスケール・層を選択。</div>`;
  html += `<div class="mat-wrap"><table class="mat"><thead><tr><th>層 / ステージ</th>${D.scales.map(sc => `<th>${sc.name}<br>${sc.H}×${sc.W} · ${sc.role}</th>`).join("")}</tr></thead><tbody>`;
  for (const sid of D.stageOrder) {
    const title = sid === "in" ? `入力 (${IN_LABEL})` : D.scales[0].stages[sid].title;
    html += `<tr><td class="st-col">${esc(title)}<span class="sub">${esc(MAT_SUB[sid] || "")}</span></td>`;
    for (let s = 0; s < 3; s++) {
      const st = D.scales[s].stages[sid], act = selScale === s && selStage === sid ? " active" : "";
      const extra = cd && (sid === "cv3_2" || sid === "sig") ? `最大 ${fmtScore(cd.scales[s].maxscore)}`
        : cd && sid === "kpt" ? `最大 ${fmtScore(cd.scales[s].kptMaxVis)}`
        : `${st.C}ch · ${st.H}×${st.W}`;
      html += `<td class="cell${act}" data-jump="${s},${sid}"><canvas data-all-st="${s},${sid}"></canvas><div class="meta">${extra}</div></td>`;
    }
    html += `</tr>`;
  }
  body.innerHTML = html + `</tbody></table></div>`;
  for (const c of body.querySelectorAll("canvas[data-all-st]")) { const [s, sid] = c.dataset.allSt.split(","); colorized(stageMapSrc(+s, sid), c); }
}

async function fillValues() {
  const body = $("val-body"), sc = curScale(), cd = clsData(), fBoxes = filteredBoxes(), fCands = filteredCands();
  const dflForInput = cd ? cd.dfl : D.dfl;
  const focusKpt = IS_POSE ? selCls : null;
  const drawTarget = async (g, s, lw, label, showExtras = true) => {
    if (fBoxes.length) {
      if (IS_SEG && showExtras) await drawSegMasks(g, fBoxes, D.names, Math.round(640 * s), 0.45);
      drawBoxes(g, fBoxes, D.names, s, lw, label);
      if (IS_POSE && showExtras) drawPoseSkeletons(g, fBoxes, D.pose, s, 0.25, focusKpt);
    } else if (cd) drawDflAnchorBox(g, dflForInput, s, lw, label);
  };
  const ic = $("in-canvas");
  if (ic) {
    if (showHeat && selStage !== "out") overlay(ic, activeMapSrc(), 0.72).then(g => drawTarget(g, 1, 2, false, !IS_SEG));
    else overlay(ic, null).then(g => drawTarget(g, 1, 4, true, true));
  }
  if (selStage !== "out" && selFn !== null) {
    let fd = null;
    if (gran === "onnx") {
      const op = onnxListOf(selScale, selStage)[selFn];
      if (op && op.ptFn !== null && op.ptFn !== undefined) fd = fnResolved(selScale, selStage, op.ptFn);
    } else {
      fd = fnResolved(selScale, selStage, selFn);
    }
    if (fd) {
      for (const c of body.querySelectorAll("canvas[data-fn-main]")) colorized(fd.mean, c);
      for (const c of body.querySelectorAll("canvas[data-fn-ov]")) overlay(c, fd.mean, 0.72, 320).then(g => drawTarget(g, 0.5, 1.8, false, !IS_SEG));
      for (const c of body.querySelectorAll("canvas[data-fn-ch]")) { const item = fd.ch[+c.dataset.fnCh]; if (item && item.img) colorized(item.img, c); }
    }
  } else if (selStage !== "out") {
    const st = sc.stages[selStage], mainSrc = stageMapSrc(selScale, selStage);
    for (const c of body.querySelectorAll("canvas[data-st-main]")) colorized(mainSrc, c);
    for (const c of body.querySelectorAll("canvas[data-st-ov]")) overlay(c, mainSrc, 0.72, 320).then(g => drawTarget(g, 0.5, 1.8, false, !IS_SEG));
    for (const c of body.querySelectorAll("canvas[data-ch]")) colorized(st.chPool[String(st.ch[+c.dataset.ch].idx)], c);
    if (cd && CAM_STAGES.has(selStage)) {
      const chs = cd.scales[selScale].cams[selStage]?.ch || [];
      for (const c of body.querySelectorAll("canvas[data-cam-ch]")) { const item = chs[+c.dataset.camCh]; if (item && item.img) colorized(item.img, c); }
    }
    if (selStage === "dfl") {
      const sides = cd ? cd.scales[selScale].dflSides : st.sides;
      for (const c of body.querySelectorAll("canvas[data-dfl-side]")) colorized(sides[+c.dataset.dflSide].img, c);
    }
    if (IS_POSE && cd) {
      const csc = cd.scales[selScale];
      for (const c of body.querySelectorAll("canvas[data-kpt-comp]")) {
        const w = c.dataset.kptComp;
        colorized(w === "dx" ? csc.dxImg : w === "dy" ? csc.dyImg : csc.visLogitImg, c);
      }
    }
    if (IS_POSE && selStage === "kpt" && st.kptMaps) {
      for (const c of body.querySelectorAll("canvas[data-kpt-grid]")) {
        const km = st.kptMaps[+c.dataset.kptGrid];
        if (km) colorized(km.img || km.rawImg || BLANK_IMG, c);
      }
    }
  } else {
    for (const c of body.querySelectorAll("canvas[data-out-lv]")) overlay(c, stageMapSrc(+c.dataset.outLv, "sig"), 0.72, 320);
    const fc = $("fig-cand"); if (fc) overlay(fc, null, 0, 320).then(g => { g.globalAlpha = 0.6; drawBoxes(g, fCands, D.names, 0.5, 1.5, false); g.globalAlpha = 1; });
    const ff = $("fig-final"); if (ff) overlay(ff, null, 0, 320).then(g => drawTarget(g, 0.5, 2, true, true));
  }
  if (D.seg) {
    for (const c of body.querySelectorAll("canvas[data-proto]")) {
      const p = D.seg.protos[+c.dataset.proto];
      if (p) colorized(p.img, c);
    }
    const fso = $("fig-seg-one");
    if (fso) {
      const b = fBoxes[+fso.dataset.inst];
      if (b) overlay(fso, null, 0, 320).then(async g => { await drawSegMasks(g, [b], D.names, 320, 0.58); drawBoxes(g, [b], D.names, 0.5, 2.5, true); });
    }
  }
  const fpo = $("fig-pose-one");
  if (fpo && D.pose) {
    const b = fBoxes[+fpo.dataset.inst];
    if (b) overlay(fpo, null, 0, 320).then(g => { drawBoxes(g, [b], D.names, 0.5, 2, false); drawPoseSkeletons(g, [b], D.pose, 0.5, 0.25, focusKpt); });
  }
  const fd = $("fig-dfl");
  if (fd) {
    const firstKey = Object.keys(D.classes)[0];
    const f = selStage === "dfl" ? (cd ? cd.scales[selScale].dfl : D.classes[String(IS_POSE ? firstKey : (D.boxes[0]?.cls ?? 0))].scales[selScale].dfl) : (cd ? cd.dfl : D.dfl);
    drawDflFigure(fd, D.image, f);
  }
}

/* ================= イベント・初期化 ================= */
function badge() {
  const cd = clsData();
  if (cd) {
    $("det-badge").textContent = IS_POSE
      ? `関節: ${cd.id}:${cd.name} (${cd.count}/${D.boxes.length}人 · 最大 ${fmtScore(cd.maxscore)})`
      : `表示: ch${cd.id} ${cd.name}` + (cd.count ? ` ×${cd.count}` : ` (${fmtScore(cd.maxscore)})`);
    return;
  }
  const c = {}; for (const b of D.boxes) c[b.name] = (c[b.name] || 0) + 1;
  $("det-badge").textContent = "検出: " + Object.entries(c).map(([k, v]) => v > 1 ? `${k}×${v}` : k).join(" · ");
}
function strip() {
  const sc = curScale(), el = $("calc-strip");
  if (selFn !== null && gran === "onnx") {
    const u = onnxListOf(selScale, selStage)[selFn];
    if (u) {
      const ttl = selStage === "out" ? HEAD_NAME : `${sc.name} · ${sc.stages[selStage].title}`;
      el.innerHTML = `${esc(ttl)} → <b>${esc(u.onnxOp)}</b> (${esc(u.onnxName)}) <span class="m">· ${esc(u.lhs)} = ${esc(u.rhs)} · ${tup(u.out)}${u.params ? ` · ${fmt(u.params)} params` : ""}</span>`;
      return;
    }
  }
  if (selStage === "out") { el.innerHTML = `${HEAD_NAME} 出力 · (${OUT_SHAPE.join(", ")}) <span class="m">· P3 (6400) + P4 (1600) + P5 (400) → NMS · ONNX ${HEAD_ONNX.total} ops · 合計 ${fmt(D.detectParams)} params</span>`; return; }
  const st = sc.stages[selStage];
  if (selFn !== null) {
    const fd = fnResolved(selScale, selStage, selFn);
    if (fd) {
      el.innerHTML = `${sc.name} · ${esc(st.title)} → <b>${esc(fd.op)}</b> <span class="m">· ${esc(fd.code)} · ${tup(fd.inShape)} → ${tup(fd.outShape)}${fd.params ? ` · ${fmt(fd.params)} params` : ""}</span>`;
      return;
    }
  }
  el.innerHTML = `${sc.name} · ${esc(st.title)} <span class="m">· ${esc(st.path)} · ${esc(st.op)} · → (1,${st.C},${st.H},${st.W})${st.params ? ` · ${fmt(st.params)} params` : ""}</span>`;
}
function renderAll() { renderDiagram(); renderValues(); strip(); }
function toggleExpandStage(sid, want) {
  if (!fnListOf(selScale, sid).length) return;
  const open = want ?? !expandedStages.has(sid);
  if (open) expandedStages.add(sid);
  else { expandedStages.delete(sid); if (selStage === sid) selFn = null; }
  renderAll();
}
function setClass(val) {
  selCls = val === "" || val === null || val === undefined ? null : +val;
  selInst = 0;
  clsPicker.syncControls(); badge(); renderAll();
}
const clsPicker = createClassPicker(IS_POSE
  ? { getData: () => D, getSelected: () => selCls, getClassInfo: cid => D.classes[String(cid)], onSelect: setClass, itemLabel: "関節", unitSuffix: "点", idPrefix: "", allLabel: "全関節" }
  : { getData: () => D, getSelected: () => selCls, getClassInfo: cid => D.classes[String(cid)], onSelect: setClass });

$("canvas").addEventListener("click", e => {
  const ex = e.target.closest("[data-exp-st]"); if (ex) { toggleExpandStage(ex.dataset.expSt); return; }
  const fn = e.target.closest(".fn-node[data-st][data-fn]");
  if (fn) { selStage = fn.dataset.st; selFn = +fn.dataset.fn; mode = "sel"; renderAll(); return; }
  const n = e.target.closest("[data-st]");
  if (n) { selStage = n.dataset.st; selFn = null; mode = "sel"; renderAll(); }
});
$("canvas").addEventListener("dblclick", e => {
  if (e.target.closest("[data-exp-st], .fn-node")) return;
  const n = e.target.closest(".node[data-st], .fn-outer[data-st]");
  if (n) toggleExpandStage(n.dataset.st);
});
function setGran(next) {
  if (gran === next) return;
  const prevFn = selFn;
  gran = next;
  $("gran-onnx").classList.toggle("active", gran === "onnx");
  $("gran-pt").classList.toggle("active", gran === "pytorch");
  if (gran === "pytorch") expandedStages.delete("out");
  if (prevFn !== null) {
    if (gran === "pytorch") {
      const ou = onnxListOf(selScale, selStage)[prevFn];
      selFn = (selStage !== "out" && ou && ou.ptFn !== null && ou.ptFn !== undefined && ptFnListOf(selScale, selStage)[ou.ptFn]) ? ou.ptFn : null;
    } else {
      const idx = onnxListOf(selScale, selStage).findIndex(o => o.ptFn === prevFn);
      selFn = idx >= 0 ? idx : null;
    }
  }
  renderAll();
}
$("gran-onnx").onclick = () => setGran("onnx");
$("gran-pt").onclick = () => setGran("pytorch");
$("expand-all-fn").onclick = () => {
  if (expandedStages.size) { expandedStages.clear(); selFn = null; }
  else { for (const sid of [...D.stageOrder, "out"]) if (fnListOf(selScale, sid).length) expandedStages.add(sid); }
  renderAll();
};
$("scale-seg").addEventListener("click", e => {
  const b = e.target.closest("button[data-scale]");
  if (b) {
    selScale = +b.dataset.scale;
    if (selFn !== null && selFn >= fnListOf(selScale, selStage).length) selFn = null;
    renderAll();
  }
});
$("thumb-size").addEventListener("input", e => { thumbSize = +e.target.value; $("thumb-val").textContent = thumbSize + "px"; renderDiagram(); });
$("val-body").addEventListener("click", e => {
  const ex = e.target.closest("[data-exp-st]"); if (ex) { toggleExpandStage(ex.dataset.expSt); return; }
  const pf = e.target.closest("[data-pick-fn]"); if (pf) { selFn = +pf.dataset.pickFn; expandedStages.add(selStage); renderAll(); return; }
  const fb = e.target.closest("[data-fn-back]"); if (fb) { selFn = null; renderAll(); return; }
  const h = e.target.closest("[data-heat]"); if (h) { showHeat = h.dataset.heat === "1"; renderValues(); return; }
  const op = e.target.closest("[data-open-picker]"); if (op) { clsPicker.toggle(true); return; }
  const sc = e.target.closest("[data-set-cls]"); if (sc) { setClass(sc.dataset.setCls); return; }
  const pk = e.target.closest("[data-pick-cls]"); if (pk) { const cid = +pk.dataset.pickCls; setClass(selCls === cid ? null : cid); return; }
  const ins = e.target.closest("[data-inst]"); if (ins) { selInst = +ins.dataset.inst; renderValues(); return; }
  const tp = e.target.closest("[data-toggle-protos]"); if (tp) { showAllProtos = !showAllProtos; renderValues(); return; }
  const jp = e.target.closest("[data-jump]"); if (jp) { const [s, sid] = jp.dataset.jump.split(","); selScale = +s; selStage = sid; selFn = null; mode = "sel"; renderAll(); }
});
$("mode-sel").onclick = () => { mode = "sel"; renderValues(); };
$("mode-branch").onclick = () => { mode = "branch"; renderValues(); };
$("mode-matrix").onclick = () => { mode = "matrix"; renderValues(); };
addEventListener("keydown", e => {
  if (e.target.closest("input,textarea,button,select")) return;
  if (e.key === "1" || e.key === "2" || e.key === "3") { selScale = +e.key - 1; renderAll(); return; }
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    const d = e.key === "ArrowDown" ? 1 : -1;
    const fns = expandedStages.has(selStage) ? fnListOf(selScale, selStage) : [];
    if (fns.length) {
      const nextFn = selFn === null ? (d > 0 ? 0 : -1) : selFn + d;
      if (nextFn >= 0 && nextFn < fns.length) { selFn = nextFn; renderAll(); return; }
      if (selFn !== null && nextFn < 0) { selFn = null; renderAll(); return; }
    }
    const idx = NAV_ORDER.indexOf(selStage);
    selStage = NAV_ORDER[Math.max(0, Math.min(NAV_ORDER.length - 1, idx + d))];
    selFn = null;
    renderAll();
  }
  if (e.key === "Enter") toggleExpandStage(selStage);
});

$("head-title").textContent = D.title || "YOLO11n Detect Head";
$("parent-link").href = D.parentPage || "yolo11_viz.html";
$("parent-link").textContent = D.parentLabel || "← YOLO11n 全体";
$("gran-onnx").textContent = `ONNX (${HEAD_ONNX.total})`;
$("gran-pt").textContent = `PyTorch (${PT_FN_TOTAL})`;
$("head-nav").innerHTML = [
  { key: "yolov8", label: "v8", file: "yolov8n_detect_head_viz.html", title: "YOLOv8n Detect Head" },
  { key: "yolov8_seg", label: "v8-seg", file: "yolov8n_segment_head_viz.html", title: "YOLOv8n-seg Segment Head" },
  { key: "yolov8_pose", label: "v8-pose", file: "yolov8n_pose_head_viz.html", title: "YOLOv8n-pose Pose Head" },
  { key: "yolov9", label: "v9", file: "yolov9t_detect_head_viz.html", title: "YOLOv9t Detect Head" },
  { key: "yolov10", label: "v10", file: "yolov10n_detect_head_viz.html", title: "YOLOv10n v10Detect Head" },
  { key: "yolo11", label: "11", file: "yolo11n_detect_head_viz.html", title: "YOLO11n Detect Head" },
  { key: "yolo11_seg", label: "11-seg", file: "yolo11n_segment_head_viz.html", title: "YOLO11n-seg Segment Head" },
  { key: "yolo11_pose", label: "11-pose", file: "yolo11n_pose_head_viz.html", title: "YOLO11n-pose Pose Head" },
  { key: "yolo12", label: "12", file: "yolo12n_detect_head_viz.html", title: "YOLO12n Detect Head" },
  { key: "yolo26", label: "26", file: "yolo26n_detect_head_viz.html", title: "YOLO26n Detect Head" },
  { key: "yolo26_seg", label: "26-seg", file: "yolo26n_segment_head_viz.html", title: "YOLO26n-seg Segment26 Head" },
  { key: "yolo26_pose", label: "26-pose", file: "yolo26n_pose_head_viz.html", title: "YOLO26n-pose Pose26 Head" },
].map(h => `<a href="${h.file}" class="${h.key === HEAD_KEY ? "active" : ""}" title="${h.title}">${h.label}</a>`).join("");
$("thumb-size").value = String(thumbSize);
$("thumb-val").textContent = thumbSize + "px";
if (IS_POSE) {
  const bar = $("cls-drawer").querySelector(".cls-drawer-bar");
  bar.querySelector(".lbl").textContent = "関節（17点）を選択:";
  $("cls-search").placeholder = "関節名・番号で検索 (例: 鼻, 手首, 肩, 0)";
  $("cls-sort-id").textContent = "0–16 順";
  $("cls-drawer-all").textContent = "全関節";
}

bindDivider($("divider"), "pane-left", "pane-right", 120);
clsPicker.populate();
badge();
renderAll();
