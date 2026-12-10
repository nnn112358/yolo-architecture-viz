/* ================= データ定数・UI 状態・共通アクセサ ================= */
const D = /*__HEAD_DATA__*/;
const HEAD_ONNX = /*__HEAD_ONNX__*/;
const HEAD_NAV = /*__HEAD_NAV__*/;

const IS_POSE = D.headType === "pose";
const IS_SEG = D.headType === "seg";
const REG_MAX = D.regMax ?? 16;
const HEAD_KEY = D.modelId || (IS_POSE ? "yolo11_pose" : IS_SEG ? "yolo11_seg" : "yolo11");
const HEAD_NAME = D.headCls ? `${D.headCls} Head` : (IS_POSE ? "Pose Head" : IS_SEG ? "Segment Head" : "Detect Head");
const OUT_SHAPE = D.outShape || [1, 84, 8400];
const PICK_NAMES = D.pickerNames || D.names;
const IN_LABEL = (D.inNames || ["x16", "x19", "x22"]).join(" / ");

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

const UFAM = {
  conv: "conv", convtranspose: "conv", concat: "structure", split: "structure", slice: "structure",
  reshape: "structure", transpose: "structure", resize: "structure",
  add: "ff", sub: "ff", mul: "ff", div: "ff",
  maxpool: "router", averagepool: "router", matmul: "attention", softmax: "attention", sigmoid: "output",
};

const ONNX_OP_LABEL = {
  Add: "+ Add", Sub: "− Sub", Mul: "× Mul", Div: "÷ Div",
  Sigmoid: "Sigmoid", Softmax: "Softmax", Concat: "Concat", Split: "Split",
  Slice: "Slice", Reshape: "Reshape", Transpose: "Transpose",
};

const MAT_SUB = {
  in: `入力 · PAN 出力 (${IN_LABEL})`,
  cv2_0: REG_MAX === 1 ? "BOX 枝 · Conv(C_in→16, k=3)" : "BOX 枝 · Conv(C_in→64, k=3)",
  cv2_1: REG_MAX === 1 ? "BOX 枝 · Conv(16→16, k=3)" : "BOX 枝 · Conv(64→64, k=3)",
  cv2_2: REG_MAX === 1 ? "BOX 枝 · Conv2d(16→4 直接距離)" : "BOX 枝 · Conv2d(64→64, k=1)",
  dfl: REG_MAX === 1 ? "BOX 枝 · DFLなし → 4辺距離" : "BOX 枝 · softmax(16) → 4辺距離",
  cv3_0: "CLASS 枝 · Conv(C_in→80, k=3)", cv3_1: "CLASS 枝 · Conv(80→80, k=3)",
  cv3_0_0: "CLASS 枝 · DWConv(C_in, k=3)", cv3_0_1: IS_POSE ? "CLASS 枝 · PWConv(C_in→64, k=1)" : "CLASS 枝 · PWConv(C_in→80, k=1)",
  cv3_1_0: IS_POSE ? "CLASS 枝 · DWConv(64, k=3)" : "CLASS 枝 · DWConv(80, k=3)", cv3_1_1: IS_POSE ? "CLASS 枝 · PWConv(64→64, k=1)" : "CLASS 枝 · PWConv(80→80, k=1)",
  cv3_2: IS_POSE ? "CLASS 枝 · Conv2d(64→1 logit)" : "CLASS 枝 · Conv2d(80→80 logits)",
  sig: IS_POSE ? "CLASS 枝 · sigmoid → person 確信度" : "CLASS 枝 · sigmoid → 80ch 確信度",
  cv4_0: IS_SEG ? "MASK 枝 · Conv(C_in→32, k=3)" : "POSE 枝 · Conv(C_in→51, k=3)",
  cv4_1: IS_SEG ? "MASK 枝 · Conv(32→32, k=3)" : "POSE 枝 · Conv(51→51, k=3)",
  cv4_2: IS_SEG ? "MASK 枝 · Conv2d(32→32 係数)" : "POSE 枝 · Conv2d(51→51 = 17×3)",
  kpt: "POSE 枝 · 17 関節座標 & 可視確信度",
  proto_fuse: "PROTO26 · P3+P4+P5 融合 (80×80)",
  proto_cv1: "PROTO (共有) · Conv(64→64, 80×80)",
  proto_up: "PROTO (共有) · ConvT 2×2 (→160×160)",
  proto_cv2: "PROTO (共有) · Conv(64→64, 160×160)",
  proto_cv3: "PROTO (共有) · 32 ベースマスク",
};

// UI 状態
let selScale = IS_SEG ? 0 : 2;
let selStage = IS_POSE ? "kpt" : IS_SEG ? "proto_cv3" : "cv3_2";
let selFn = null;
let selCls = null;
let selInst = 0;
let showAllProtos = false;
let mode = "sel";       // "sel" | "branch" | "matrix"
let showHeat = false;
let gran = "onnx";      // "onnx" | "pytorch"
let thumbSize = IS_SEG ? 32 : IS_POSE ? 36 : 44;
const expandedStages = new Set();

const overlay = (canvas, heatSrc, alpha = 0.68, size = 640) => overlayImg(canvas, D.image, heatSrc, alpha, size);

function hl(t) {
  const h = t.indexOf("#"), code = h < 0 ? t : t.slice(0, h), cm = h < 0 ? "" : t.slice(h);
  const c = esc(code).replace(/(\b(?:F|torch|nn|onnx)\.\w+|\.(?:view|softmax|sigmoid|sum)(?=\())|(\b(?:x\d*(?:_\d+)?|o\d+(?:_\d+)?)\b)/g,
    (m, f, v) => f ? `<span class="f">${f}</span>` : `<span class="v">${v}</span>`);
  return c + (cm ? `<span class="c">${esc(cm)}</span>` : "");
}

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
  return ONNX_OP_LABEL[u.onnxOp] || u.onnxOp;
}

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

function activeFnResolved() {
  if (selFn === null || selStage === "out") return null;
  if (gran === "onnx") {
    const op = onnxListOf(selScale, selStage)[selFn];
    return (op && op.ptFn !== null && op.ptFn !== undefined) ? fnResolved(selScale, selStage, op.ptFn) : null;
  }
  return fnResolved(selScale, selStage, selFn);
}

function stageMapSrc(s, sid) {
  const st = D.scales[s].stages[sid], cd = clsData();
  if (!cd) return st.mean;
  const sc = cd.scales[s];
  if (IS_POSE && sid === "kpt") return sc.visProbImg || BLANK_IMG;
  if (IS_POSE && sid === "cv4_2") return sc.visLogitImg || BLANK_IMG;
  if (sid === "cv3_2") return sc.logitImg;
  if (sid === "sig") return sc.sigImg || BLANK_IMG;
  if (sid === "dfl") return sc.dflCam || BLANK_IMG;
  if (CAM_STAGES.has(sid)) return (sc.cams[sid] && sc.cams[sid].cam) || BLANK_IMG;
  return st.mean;
}

function activeMapSrc() {
  const fd = activeFnResolved();
  if (fd && fd.mean) return fd.mean;
  return selStage === "out" ? BLANK_IMG : stageMapSrc(selScale, selStage);
}

const stageThumbKey = (s, sid) => `${s}:${sid}:${selCls === null ? "all" : selCls}`;

function dflEntryFor(sid) {
  const cd = clsData();
  if (sid === "dfl") {
    if (cd) return cd.scales[selScale].dfl;
    const key = IS_POSE ? Object.keys(D.classes)[0] : String(D.boxes[0]?.cls ?? 0);
    return D.classes[key].scales[selScale].dfl;
  }
  return cd ? cd.dfl : D.dfl;
}

function headBranches(sc) {
  const hasDw = CLS_IDS.includes("cv3_0_0");
  const boxDesc = REG_MAX === 1 ? "3×3 Conv ×2 → 1×1 Conv 4ch 直接距離" : "3×3 Conv ×2 → 1×1 Conv 64ch → DFL";
  const clsDesc = `${hasDw ? "DWConv 3×3 + PWConv 1×1 ×2" : "標準 3×3 Conv ×2"} → 1×1 Conv ${IS_POSE ? "1ch person" : "80ch"} → Sigmoid`;
  if (IS_SEG) {
    return [
      { ids: BOX_IDS, colTitle: `BOX · cv2.${sc.s} (${fmt(sc.boxParams)}p)`, align: "start", dxPad: -6, secTitle: `BOX 枝 · cv2.${sc.s}（${boxDesc}）` },
      { ids: CLS_IDS, colTitle: `CLASS · cv3.${sc.s} (${fmt(sc.clsParams)}p)`, align: "middle", dxPad: 0, secTitle: `CLASS 枝 · cv3.${sc.s}（${clsDesc}）` },
      { ids: EXTRA_IDS, colTitle: `MASK 係数 · cv4.${sc.s} (${fmt(sc.maskParams)}p)`, align: "middle", dxPad: 0, secTitle: `MASK 係数枝 · cv4.${sc.s}（3×3 Conv ×2 → 1×1 Conv 32ch マスク係数）` },
      { ids: PROTO_IDS, colTitle: `${D.isProto26 ? "PROTO26 · P3-P5" : "PROTO · P3共有"} (${fmt(sc.protoParams)}p)`, align: "end", dxPad: 6, sharedProto: true, secTitle: `PROTO 枝 · proto（P3 x16 共有 · Conv 3×3 → ConvT 2×2 ↑2 → Conv 3×3 → 32 ベースマスク 160×160）` },
    ];
  }
  if (IS_POSE) {
    return [
      { ids: BOX_IDS, colTitle: `BOX 枝 · cv2.${sc.s} (${fmt(sc.boxParams)}p)`, align: "start", dxPad: -6, secTitle: `BOX 枝 · cv2.${sc.s}（${boxDesc}）` },
      { ids: CLS_IDS, colTitle: `CLASS 枝 · cv3.${sc.s} (${fmt(sc.clsParams)}p)`, align: "middle", dxPad: 0, secTitle: `CLASS 枝 · cv3.${sc.s}（${clsDesc}）` },
      { ids: EXTRA_IDS, colTitle: `POSE 枝 · cv4.${sc.s} (${fmt(sc.kptParams)}p)`, align: "end", dxPad: 6, secTitle: `POSE 枝 · cv4.${sc.s}（3×3 Conv ×2 → 1×1 Conv 51ch → Kpts Decode 17 関節）` },
    ];
  }
  return [
    { ids: BOX_IDS, colTitle: `BOX 枝 · cv2.${sc.s} (${fmt(sc.boxParams)}p)`, align: "start", dxPad: -8, secTitle: `BOX 枝 · cv2.${sc.s}（${boxDesc}）` },
    { ids: CLS_IDS, colTitle: `CLASS 枝 · cv3.${sc.s} (${fmt(sc.clsParams)}p)`, align: "end", dxPad: 8, secTitle: `CLASS 枝 · cv3.${sc.s}（${clsDesc}）` },
  ];
}

function cv2NoteHtml() {
  return REG_MAX === 1
    ? `<div class="note">4 チャンネルの内訳（DFL なし）: <code>ch 0</code>=左 (l)、<code>ch 1</code>=上 (t)、<code>ch 2</code>=右 (r)、<code>ch 3</code>=下 (b) の距離（グリッド単位）を直接出力します。</div>`
    : `<div class="note">64 チャンネルの内訳: <code>ch 0–15</code> が左辺、<code>ch 16–31</code> が上辺、<code>ch 32–47</code> が右辺、<code>ch 48–63</code> が下辺の 16 段階ビンに対応します。</div>`;
}

function dflBoxSection(f, locText, figSize) {
  const hdr = f.probs
    ? `代表アンカーの DFL ${REG_MAX} 段階分布（${locText}）`
    : `代表アンカーの 4 辺直接予測値（DFL なし, reg_max=1 · ${locText}）`;
  const figLbl = f.probs ? `期待値 × ${f.stride} = 中心からの距離` : `予測値 × ${f.stride} = 中心からの距離`;
  return `<div class="sec">${hdr}</div><div class="tensors"><div class="tbox dfl">${dflSVG(f)}</div><div class="tbox"><div class="t">${figLbl}</div>${canv(`id="fig-dfl"`, figSize)}</div></div>`;
}
