const SAMPLE = /*__DATA__*/;
const OPS = /*__OPS__*/;
const UVALS = /*__UNITVALS__*/;  // 層の途中の各演算の実際の出力（バスの写真）
const ONNX_OPS = /*__ONNX_OPS__*/;
let D = SAMPLE;

const tup = s => !s ? "unknown" : s.length ? "(" + s.join(",") + ")" : "scalar";
const shapeTxt = s => !s ? "unknown" : (Array.isArray(s[0]) ? s.map(tup).join(" ") : tup(s));
const overlay = (canvas, heatSrc, alpha = 0.6, size = 640) => overlayImg(canvas, D.image, heatSrc, alpha, size);

/* ================= モデルの構造 ================= */
const META = SAMPLE.meta;
const N = META.n;
const HEAD = META.headIdx;
const TASK = META.task || "detect";
const NC = META.nc || Object.keys(SAMPLE.names).length;
const IMGSZ = META.imgsz || 640;
const ONNX_FILE = (META.weights || "model.pt").replace(/\.pt$/, ".onnx");
const ONNX_TOTAL = Object.values(ONNX_OPS).reduce((s, l) => s + l.units.length, 0);
const PT_TOTAL = Object.values(OPS).reduce((s, l) => s + l.units.length, 0);
const spec = i => OPS[i].spec, typ = i => OPS[i].type;
const inputsOf = i => { const f = OPS[i].f; return (Array.isArray(f) ? f : [f]).map(j => j < 0 ? i + j : j); };
const usersOf = i => [...Array(N).keys()].filter(j => inputsOf(j).includes(i));
const vname = j => j < 0 ? "x" : "x" + j;
const outShape = i => i < 0 ? [1, 3, IMGSZ, IMGSZ] : i < HEAD ? [1, D.layers[i].C, D.layers[i].H, D.layers[i].W] : D.out_shape;
const paramsOf = i => {
  const seen = new Set();
  return OPS[i].units.reduce((s, u) => {
    if (!u.params) return s;
    const p = u.ops && u.ops[0] && u.ops[0].path;
    if (p && seen.has(p)) return s;
    if (p) seen.add(p);
    return s + u.params;
  }, 0);
};
const FAM = {
  Conv: "conv", DWConv: "conv", SCDown: "conv", AConv: "conv", HGStem: "conv",
  C3k2: "ff", C2f: "ff", C2fCIB: "ff", ELAN1: "ff", RepNCSPELAN4: "ff", HGBlock: "ff", RepC3: "ff",
  SPPF: "router", SPPELAN: "router",
  C2PSA: "attention", PSA: "attention", A2C2f: "attention", AIFI: "attention",
  Upsample: "structure", Concat: "structure",
  Detect: "output", v10Detect: "output", Segment: "output", Segment26: "output", Pose: "output", Pose26: "output",
  Classify: "output", Depth: "output", SemanticSegment: "output", RTDETRDecoder: "output",
};
const famOf = i => i < 0 ? "structure" : (typ(i) === "A2C2f" && spec(i).includes("a2=False") ? "ff" : (FAM[typ(i)] || "structure"));
const COL = i => META.colOf[i];
const ROW = META.rowOf;
const NROWS = Math.max(...ROW) + 1;
const NAME = META.names;
const COLS = META.cols;
const NCOLS = COLS.length;
const ROLE = META.roles;
const ATTN_LAYER = META.attnLayer;
const REG_MAX = META.regMax;
const MODEL_LINKS = [
  { id: "yolov8", label: "v8", file: "yolov8_viz.html", title: "YOLOv8n" },
  { id: "yolov8_seg", label: "v8-seg", file: "yolov8_seg_viz.html", title: "YOLOv8n-seg" },
  { id: "yolov8_pose", label: "v8-pose", file: "yolov8_pose_viz.html", title: "YOLOv8n-pose" },
  { id: "yolov8_cls", label: "v8-cls", file: "yolov8_cls_viz.html", title: "YOLOv8n-cls (ImageNet 1000)" },
  { id: "yolov9", label: "v9", file: "yolov9_viz.html", title: "YOLOv9t" },
  { id: "yolov10", label: "v10", file: "yolov10_viz.html", title: "YOLOv10n" },
  { id: "yolo11", label: "11", file: "yolo11_viz.html", title: "YOLO11n" },
  { id: "yolo11_seg", label: "11-seg", file: "yolo11_seg_viz.html", title: "YOLO11n-seg" },
  { id: "yolo11_pose", label: "11-pose", file: "yolo11_pose_viz.html", title: "YOLO11n-pose" },
  { id: "yolo12", label: "12", file: "yolo12_viz.html", title: "YOLO12n" },
  { id: "yolo26", label: "26", file: "yolo26_viz.html", title: "YOLO26n" },
  { id: "yolo26_seg", label: "26-seg", file: "yolo26_seg_viz.html", title: "YOLO26n-seg" },
  { id: "yolo26_pose", label: "26-pose", file: "yolo26_pose_viz.html", title: "YOLO26n-pose" },
  { id: "yolo26_depth", label: "26-depth", file: "yolo26_depth_viz.html", title: "YOLO26n-depth (単眼深度推定)" },
  { id: "yolo26_sem", label: "26-sem", file: "yolo26_sem_viz.html", title: "YOLO26n-sem (Semantic Seg)" },
  { id: "rtdetr_l", label: "RT-DETR", file: "rtdetr_l_viz.html", title: "RT-DETR-L (Transformer)" },
];
const HEAD_PAGES = {
  yolov8: ["yolov8n_detect_head_viz.html", "Detect Head 詳細 →"],
  yolov8_seg: ["yolov8n_segment_head_viz.html", "Segment Head 詳細 →"],
  yolov8_pose: ["yolov8n_pose_head_viz.html", "Pose Head 詳細 →"],
  yolov9: ["yolov9t_detect_head_viz.html", "Detect Head 詳細 →"],
  yolov10: ["yolov10n_detect_head_viz.html", "v10Detect Head 詳細 →"],
  yolo11: ["yolo11n_detect_head_viz.html", "Detect Head 詳細 →"],
  yolo11_seg: ["yolo11n_segment_head_viz.html", "Segment Head 詳細 →"],
  yolo11_pose: ["yolo11n_pose_head_viz.html", "Pose Head 詳細 →"],
  yolo12: ["yolo12n_detect_head_viz.html", "Detect Head 詳細 →"],
  yolo26: ["yolo26n_detect_head_viz.html", "Detect Head 詳細 →"],
  yolo26_seg: ["yolo26n_segment_head_viz.html", "Segment26 Head 詳細 →"],
  yolo26_pose: ["yolo26n_pose_head_viz.html", "Pose26 Head 詳細 →"],
};
const NOTES = {};
for (let i = 0; i < HEAD; i++) {
  if (typ(i) === "SPPF") NOTES[i] = "<code>max_pool2d</code> が 6 回あるのは、ultralytics が CPU では 5×5 の最大値プーリングを 1×5 と 5×1 の 2 回に分けて計算するため（結果は 5×5 と同じ）。GPU では 3 回。";
}
if (ATTN_LAYER !== null) {
  NOTES[ATTN_LAYER] = typ(ATTN_LAYER) === "A2C2f"
    ? "YOLO12 の Area Attention（<code>AAttn</code>）は、<code>nn.MultiheadAttention</code> を使わず <code>flatten</code>・<code>permute</code>・<code>split</code>・<code>@</code>・<code>softmax</code> と 7×7 depthwise 位置符号化（<code>pe</code>）で直接計算している。"
    : typ(ATTN_LAYER) === "AIFI"
      ? "RT-DETR の <code>AIFI</code>（Attention-based Intra-scale Feature Interaction）は、最高解像度ではなく最深 P5（20×20 = 400 トークン）にだけ 2D sin-cos 位置符号化付き 8-head Transformer Encoder を適用して計算量を抑えている。"
      : "注意の部分は <code>nn.MultiheadAttention</code> を使わず、<code>view</code>・<code>split</code>・<code>transpose</code>・<code>@</code>・<code>softmax</code> を直接呼んでいる。";
}
NOTES[HEAD] = TASK === "seg"
  ? "<code>Segment</code> は通常の Detect（箱 + 80 クラス）に加え、P3 特徴から <code>Proto</code>（ConvTranspose2d 含む）で 32 枚のベースマスク <code>(1,32,160,160)</code> を生成し、各アンカーで 32 個の係数（<code>cv4</code>）を予測する。検出ごとに <code>sigmoid(Σ c_k · P_k)</code> を計算して箱で切り抜くとインスタンスマスクになる。"
  : TASK === "pose"
    ? "<code>Pose</code> は person（1 クラス）の箱予測に加え、<code>cv4</code> 枝で COCO 17 関節 × 3（x, y, 可視確信度）= 51ch を各アンカーで予測する。推論時はアンカー座標と stride を使って画像座標へデコードし、確信度には <code>sigmoid</code> を掛ける。"
    : TASK === "classify"
      ? "<code>Classify</code> Head は 1×1 Conv で 1280ch に広げた後、<code>AdaptiveAvgPool2d(1)</code>（ONNX では <code>GlobalAveragePool</code>）で空間次元を 1×1 に集約し、全結合層（<code>Linear</code> / <code>Gemm</code>）で ImageNet 1000 クラスの確率を出力する。"
      : TASK === "depth"
        ? "<code>Depth</code> Head は 3 スケール（80×80・40×40・20×20）の特徴を 1×1 Conv で 256ch に揃え、アップサンプル＋加算と 3×3 Conv で段階的に融合してから <code>ConvTranspose2d</code> で 160×160 に拡大し、最後に <code>Clip → Exp</code> で正の深度値を出力する。"
        : TASK === "sem"
          ? "<code>SemanticSegment</code> は FPN の P3 出力（80×80）に 3×3 Conv + 1×1 Conv を適用して Cityscapes 19 クラスのピクセルごとのスコアマップ <code>(1, 19, 80, 80)</code> を予測する（ONNX エクスポート時は入力サイズへ拡大後 <code>ArgMax</code>）。"
          : TASK === "rtdetr"
            ? "<code>RTDETRDecoder</code> は 3 スケールの特徴から上位 300 個のオブジェクトクエリを初期選択し、6 層の <b>Multi-Scale Deformable Attention</b>（ONNX では <code>GridSample</code>）で反復的に位置とクラスを洗練する。1 対 1 マッチング学習により <b>NMS 不要</b>で直接 300 個の予測 <code>(1, 300, 6)</code> を出力する。"
            : REG_MAX === 1
              ? `${META.title} の Detect は DFL（16 段階の分布予測）を廃止し、箱の 4 辺の距離を 4ch で直接予測する（<code>reg_max=1</code>）。推論時の後処理で <code>anchors</code> から xywh に変換し <code>strides</code> 倍する。`
              : (typ(HEAD) === "v10Detect"
                ? "後半の <code>view → transpose → softmax → conv2d（重み固定の DFL）</code> から最後の <code>cat</code> までは推論時の後処理。<code>v10Detect</code> は学習時の one2many 枝と NMS-free 用の one2one 枝の両方を内蔵している。"
                : "後半の <code>view → transpose → softmax → conv2d（重み固定の DFL）</code> から最後の <code>cat</code> までは推論時だけ走る後処理。箱の 16 段階の分布を距離に直し、<code>anchors</code>（マスの中心）から xywh に変換して <code>strides</code> 倍する。");
function descOf(i) {
  if (i < 0) return `元の画像を長辺 ${IMGSZ} に縮小し、余白を灰色（114）で埋めて ${IMGSZ}×${IMGSZ} にする（letterbox）。画素値を 0〜1 にして RGB の 3 チャンネルに並べたものが <code>x</code>。`;
  const t = typ(i), [, C, H] = outShape(i);
  if (t === "Conv") return COL(i) === 0
    ? `畳み込みで特徴を抽出し（${H}×${H}, ${C}ch）、SiLU を通す。学習時の BatchNorm は推論用に Conv の重みへ融合済み。`
    : `特徴マップのチャンネル変換またはストライド 2 のダウンサンプリング（${H}×${H}, ${C}ch）を行う。`;
  if (t === "DWConv") return `Depthwise 畳み込み（グループ数 = チャンネル数）で空間解像度を半分（${H}×${H}）にしながら軽量にダウンサンプリングする。`;
  if (t === "HGStem") return `RT-DETR（HGNetv2）の入力 Stem。複数の 3×3 / 2×2 畳み込みと MaxPool を組み合わせて 1/4 解像度（${H}×${H}, ${C}ch）の初期特徴を作る。`;
  if (t === "HGBlock") return `HGNetv2 の基本ブロック。複数段の 3×3 / 5×5 Conv の出力をすべて <code>cat</code> し、1×1 Squeeze + Excitation Conv で ${C}ch に統合する。`;
  if (t === "AIFI") return `RT-DETR の Transformer Encoder 層。P5（${H}×${H} = ${H * H} マス）に 2D sin-cos 位置符号化を加えて 8-head 自己注意 + FFN で画像全体の大域文脈を統合する。`;
  if (t === "RepC3") return `RT-DETR Hybrid Encoder（CCFM）の特徴融合ブロック。1×1 Conv で 2 分岐し、片方を RepVgg ブロック列に通してから加算して ${C}ch にまとめる。`;
  if (t === "Classify") return `ImageNet ${NC} クラス分類ヘッド。1×1 Conv で 1280ch に拡張 → Global Average Pooling → 全結合層で 1000 クラスの確率を予測する。`;
  if (t === "Depth") return `YOLO26 の単眼深度推定ヘッド。3 スケールの特徴を融合し、<code>ConvTranspose2d</code> で 160×160 にアップサンプルして各ピクセルの深度マップを直接予測する。`;
  if (t === "SemanticSegment") return `YOLO26 のセマンティックセグメンテーションヘッド。P3（80×80）特徴から Cityscapes ${NC} クラスのピクセル単位クラスマップを予測する。`;
  if (t === "RTDETRDecoder") return `RT-DETR の 6 層 Deformable Transformer Decoder。300 個のオブジェクトクエリが P3/P4/P5 特徴からサンプリング（<code>GridSample</code>）して箱と 80 クラスを NMS なしで直接予測する。`;
  if (t === "SCDown") return `YOLOv10 の空間・チャンネル分離ダウンサンプリング。1×1 Conv でチャンネルを ${C} に調整してから、3×3・ストライド 2 の depthwise Conv で縦横を半分（${H}×${H}）にし、計算量を抑える。`;
  if (t === "AConv") return `YOLOv9 のダウンサンプリング層。2×2 の平均プーリング（<code>avg_pool2d</code>）で平滑化してから 3×3・ストライド 2 の Conv で縦横を半分（${H}×${H}）にし、情報の欠落を抑える。`;
  if (t === "C2f") return `1×1 Conv で広げてチャンネルを 2 つに分け（<code>chunk</code>）、片方を Bottleneck に順に通しながら途中の出力をすべて <code>cat</code> し、1×1 Conv で ${C} チャンネルにまとめる（YOLOv8/v10 の基本ブロック）。`;
  if (t === "C2fCIB") return `C2f の Bottleneck を CIB（Compact Inverted Block: depthwise Conv 中心の軽量ブロック）に置き換えた層（YOLOv10 の高チャンネル段で使用）。`;
  if (t === "C3k2") return `1×1 Conv で広げてチャンネルを 2 つに分け（<code>chunk</code>）、片方だけを ${NAME[i].includes("PSA") ? "C3k / PSABlock（畳み込み + 自己注意）" : spec(i).includes("c3k=True") ? "C3k（Bottleneck 2 段の小さな CSP）" : "Bottleneck（3×3 Conv 2 回 + 足し算の近道）"}に通す。分けた 2 つと処理した結果を <code>cat</code> して、1×1 Conv で ${C} チャンネルにまとめる。`;
  if (t === "A2C2f") return spec(i).includes("a2=True")
    ? `YOLO12 の Area-Attention ブロック（<code>A2C2f</code>）。1×1 Conv で絞った特徴を、領域分割自己注意（<code>AAttn</code>${spec(i).includes("area=4") ? ", 4 領域分割" : ", 全域 20×20 = 400 マス"}）+ MLP の <code>ABlock</code> に繰り返し通し、途中の出力をすべて <code>cat</code> して 1×1 Conv で ${C} チャンネルにまとめる。`
    : `YOLO12 の <code>A2C2f</code>（<code>a2=False</code>）。Neck 段では Area Attention を使わず <code>C3k</code> ブロックで特徴を統合し、1×1 Conv で ${C} チャンネルにまとめる。`;
  if (t === "ELAN1") return `YOLOv9 の ELAN ブロック。1×1 Conv でチャンネルを 2 つに分け、片方を 3×3 Conv で段階的に処理した途中の特徴をすべて <code>cat</code> して ${C} チャンネルに統合する。`;
  if (t === "RepNCSPELAN4") return `YOLOv9 の主力ブロック（CSP + ELAN + RepNConv）。1×1 Conv で 2 分割した特徴を RepNCSP（再パラメータ化可能な残差ブロック）と 3×3 Conv に順に通し、全段階を <code>cat</code> して ${C} チャンネルにまとめる。`;
  if (t === "SPPF") return `1×1 Conv で半分に絞ってから、5×5 の最大値プーリングを 3 回重ねる。プーリング前と 3 回分の 4 つを <code>cat</code> すると、5・9・13 マス四方を見たのと同じ範囲の情報が 1 つにまとまる。`;
  if (t === "SPPELAN") return `YOLOv9 の空間ピラミッドプーリング層。1×1 Conv でチャンネルを絞ったあと、5×5 最大値プーリングを 3 回重ねた結果をすべて <code>cat</code> し、1×1 Conv で ${C} チャンネルにまとめる。`;
  if (t === "C2PSA") return `半分のチャンネルだけを PSA（マルチヘッド自己注意 + FFN）に通す。20×20 = 400 マスのそれぞれが、他の 400 マスすべてとの関連度（400×400）を計算して画像全体の文脈を集める。`;
  if (t === "PSA") return `YOLOv10 の Partial Self-Attention。チャンネルを半分に分け、片方だけをマルチヘッド自己注意 + FFN に通して 20×20 = 400 マス全体の大域的な文脈を取り込み、もう片方と <code>cat</code> して戻す。`;
  if (t === "Upsample") return `最近傍補間（<code>F.interpolate</code>, nearest）で縦横を 2 倍（${H}×${H}）にする。学習するパラメータはない。`;
  if (t === "Concat") return `<code>torch.cat(dim=1)</code> でチャンネル方向に並べる（${inputsOf(i).map(j => `${vname(j)} ${outShape(j)[1]}ch`).join(" + ")} = ${C}ch）。深い層の「何があるか」と浅い層の「どこにあるか」を合わせる。`;
  if (t === "Segment26") return `YOLO26 の Segment26 Head。3 スケールで箱（DFL なし 4ch 直接距離）・クラス（80ch）・マスク係数（32ch）を予測し、さらに <code>Proto26</code> が P3+P4+P5 の 3 スケールを融合してから 32 枚のベースマスク <code>(1, 32, 160, 160)</code> を生成する。`;
  if (t === "Pose26") return `YOLO26 の Pose26 Head。箱（DFL なし 4ch 直接距離）・クラス（1ch: person）・17 キーポイント（51ch, 85ch 共有特徴 + RLE 学習）を予測する（<code>(1, 56, 8400)</code>）。`;
  if (t === "Segment") return `3 つの解像度（80×80・40×40・20×20）で箱（64ch）・クラス（80ch）・マスク係数（32ch）を予測し（<code>(1, 116, 8400)</code>）、並行して P3 から 32 枚のベースマスク <code>(1, 32, 160, 160)</code> を生成する。NMS 後の各検出で係数とベースマスクを合成してインスタンスマスクを作る。`;
  if (t === "Pose") return `3 つの解像度（80×80・40×40・20×20）で人物の箱（64ch）・クラス（1ch: person）・17 キーポイント（17×3 = 51ch）を予測する。全部で 8400 マス → <code>(1, 56, 8400)</code>。最後に NMS で重複を除いて人物ごとの骨格を得る。`;
  if (t === "Detect" || t === "v10Detect") {
    if (REG_MAX === 1) return `3 つの解像度（80×80・40×40・20×20）の各マスで、箱（4 辺の距離を直接予測 = 4ch, DFL なし）とクラス（80ch）を別々の枝で予測する。全部で 6400 + 1600 + 400 = 8400 マス → <code>(1, 84, 8400)</code>。`;
    return `3 つの解像度（80×80・40×40・20×20）の各マスで、箱（4 辺 × ${REG_MAX} 段階の分布 = ${4 * REG_MAX}ch）とクラス（80ch）を別々の枝で予測する。全部で 6400 + 1600 + 400 = 8400 マス → <code>(1, 84, 8400)</code>。最後に NMS（確信度 0.25 以上、IoU 0.7）で重なりを除く。`;
  }
  return "";
}

/* ---------- ユニット表示名 ---------- */
const UFAM = {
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
let gran = "onnx"; // "onnx" (ONNX 原始演算粒度) | "pytorch" (元の PyTorch ユニット粒度)
const unitsOf = i => (gran === "onnx" && ONNX_OPS[i] ? ONNX_OPS[i].units : OPS[i].units);
function unitLabel(u) {
  if (u.onnxOp) {
    if (u.onnxOp === "Conv") {
      const [, k] = /^(\d+×\d+)/.exec(u.cmt || "") || [];
      return `Conv${k ? " " + k : ""}${u.cmt.includes("s2") ? " s2" : ""}${u.cmt.includes("dw") ? " dw" : ""}`;
    }
    if (u.onnxOp === "ConvTranspose") {
      const [, k] = /^(\d+×\d+)/.exec(u.cmt || "") || [];
      const up = /↑\d+/.exec(u.cmt || "");
      return `ConvT${k ? " " + k : ""}${up ? " " + up[0] : ""}`;
    }
    if (u.onnxOp === "Gemm") return `Gemm ${u.cmt || ""}`.trim();
    if (u.onnxOp === "MaxPool") return `MaxPool ${u.cmt || ""}`.trim();
    if (u.onnxOp === "AveragePool") return `AvgPool ${u.cmt || ""}`.trim();
    if (u.onnxOp === "GlobalAveragePool") return "GlobalAvgPool";
    if (u.onnxOp === "LayerNormalization") return "LayerNorm";
    if (u.onnxOp === "Resize") return "Resize";
    return ({ Add: "+ Add", Sub: "− Sub", Mul: "× Mul", Div: "÷ Div", MatMul: "@ MatMul", Sigmoid: "Sigmoid", Softmax: "Softmax", Relu: "ReLU", Concat: "Concat", Split: "Split", Slice: "Slice", Reshape: "Reshape", Transpose: "Transpose", GridSample: "GridSample", ArgMax: "ArgMax", TopK: "TopK" })[u.onnxOp] || u.onnxOp;
  }
  if (u.kind === "conv") {
    const [, k] = /^(\d+)×/.exec(u.cmt) || [];
    const name = u.ops.length === 3 ? "Conv" : u.ops.length === 2 ? "Conv+BN" : "Conv2d";
    return `${name} ${k}×${k}${u.cmt.includes("s2") ? " s2" : ""}${u.cmt.includes("depthwise") ? " dw" : ""}`;
  }
  if (u.kind === "conv_transpose2d") return "ConvT 2×2 ↑2";
  if (u.kind === "batch_norm") return `BatchNorm${u.cmt ? " " + u.cmt : ""}`;
  if (u.kind === "max_pool2d") { const m = /\((\d+), (\d+)\)/.exec(u.rhs); return `max_pool ${m ? m[1] + "×" + m[2] : ""}`; }
  if (u.kind === "avg_pool2d") { const m = /\((\d+), (\d+)\)/.exec(u.rhs); return `avg_pool ${m ? m[1] + "×" + m[2] : ""}`; }
  if (u.kind === "adaptive_avg_pool2d") return "GlobalAvgPool";
  if (u.kind === "chunk") return "chunk(2)";
  return ({ add: "+ add", sub: "− sub", mul: "× mul", div: "÷ div", silu: "SiLU", relu: "ReLU", gelu: "GELU", linear: "Linear", layer_norm: "LayerNorm", matmul: "@ matmul", multi_head_attention_forward: "MultiheadAttn", interpolate: "interpolate", getitem: "slice", setitem: "slice=", float: "to float32", grid_sampler: "grid_sample" })[u.kind] || u.kind;
}
const dimsShort = s => {
  if (!s || !s.length) return "scalar";
  return Array.isArray(s[0])
    ? (s.every(t => t && s[0] && t.join() === s[0].join()) ? `${s.length}× ${s[0].slice(1).join("×")}` : s.map(t => (t ? t.slice(1).join("×") : "?")).join(" | "))
    : (s.length > 1 ? s.slice(1).join("×") : String(s[0]));
};

/* ================= 状態 ================= */
const expanded = new Set();
const hiddenImgs = new Set();
const hasImg = i => i >= 0 && i < HEAD && !hiddenImgs.has(i);
let sel = { layer: 0, unit: null };
let mode = "sel", showHeat = false;
let selCls = null, selInst = 0, showAllProtos = false, layerDrawerOpen = false, thumbSize = 30, lastOnnx = null;

const clsData = () => selCls === null ? null : (D.classes && D.classes[String(selCls)]) || null;
const classInfoOf = cid => (D.classes && D.classes[String(cid)]) || (D.classMeta && D.classMeta[String(cid)]) || { id: cid, name: D.names[cid], maxscore: 0, count: 0 };
const layerMapSrc = i => { const cd = clsData(); return cd ? (cd.layers[i].cam || BLANK_IMG) : D.layers[i].mean; };
const thumbKey = i => (selCls === null ? "all" : selCls) + ":" + i;
const chImg = (i, c) => c.img || (D.layers[i].chPool && D.layers[i].chPool[String(c.idx)]);
const filteredBoxes = () => selCls === null ? D.boxes : D.boxes.filter(b => b.cls === selCls);
const filteredCands = () => selCls === null ? D.cands : D.cands.filter(c => c.cls === selCls);
const activeLevels = () => { const cd = clsData(); return cd ? cd.levels : D.levels; };
const activeDfl = () => { const cd = clsData(); return cd ? cd.dfl : D.dfl; };
const activeAttn = () => { const cd = clsData(); return cd ? cd.attn : D.attn; };
const attnMapsOf = at => at.maps || (D.attnPool && D.attnPool[`${at.qx},${at.qy}`]) || [];

/* ================= 図（SVG）の配置 ================= */
const NW = 184, NH = 52, CGAP = 58, TOP = 64, DET_H = 120;
const SW = 150, SH = 34, SGX = 14, SGY = 20, SHEAD = 28, SPAD = 18;
const subCache = {};
function nodeDims() {
  if (thumbSize <= 48) return { nw: Math.max(NW, thumbSize + 142), nh: Math.max(NH, thumbSize + 22), stack: false };
  return { nw: Math.max(NW, thumbSize + 24), nh: 22 + thumbSize + 20, stack: true };
}
function subLayout(i) {
  const ck = gran + ":" + i;
  if (subCache[ck]) return subCache[ck];
  const units = unitsOf(i), ins = [];
  units.forEach(u => u.ext.forEach(e => { if (!ins.includes(e)) ins.push(e); }));
  const depth = [];
  units.forEach((u, k) => { depth[k] = Math.max(0, ...u.srcs.map(s => depth[s])) + 1; });
  const levels = [ins.map(n => ({ io: n }))];
  units.forEach((u, k) => { (levels[depth[k]] ||= []).push({ u: k }); });
  for (let d = 0; d < levels.length; d++) levels[d] ||= [];
  const per = Math.max(...levels.map(l => l.length));
  const w = Math.max(NW + 60, SPAD * 2 + per * SW + (per - 1) * SGX, `L${i} · self.model[${i}] · ${spec(i)}`.length * 6 + 84);
  const h = SHEAD + SPAD + levels.length * SH + (levels.length - 1) * SGY + SPAD;
  const pos = { io: {}, u: [] };
  levels.forEach((lv, d) => {
    if (d > 0) {
      const bx = n => { const u = units[n.u], xs = [...u.srcs.map(s => pos.u[s].cx), ...u.ext.map(e => pos.io[e].cx)]; return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : w / 2; };
      lv.forEach(n => n.bx = bx(n)); lv.sort((a, b) => a.bx - b.bx);
    }
    const tot = lv.length * SW + (lv.length - 1) * SGX; let x = (w - tot) / 2;
    const y = SHEAD + SPAD + d * (SH + SGY);
    lv.forEach(n => { const p = { x, y, w: SW, h: SH, cx: x + SW / 2 }; if (n.io) pos.io[n.io] = p; else pos.u[n.u] = p; x += SW + SGX; });
  });
  return subCache[ck] = { w, h, pos, ins };
}

let geo = null, zoom = 1;
function layout() {
  const { nw, nh } = nodeDims(), COMPACT_H = 42;
  const rowH = Array(NROWS).fill(COMPACT_H + 14), colW = Array(NCOLS).fill(NW), sizes = {};
  for (let i = 0; i < N; i++) {
    let w, h;
    if (expanded.has(i)) { const s = subLayout(i); w = s.w; h = s.h; }
    else if (i === HEAD) { w = NW; h = DET_H; }
    else if (hasImg(i)) { w = nw; h = nh; }
    else { w = NW; h = COMPACT_H; }
    sizes[i] = { w, h };
    rowH[ROW[i]] = Math.max(rowH[ROW[i]], h + (expanded.has(i) ? 18 : 14));
    colW[COL(i)] = Math.max(colW[COL(i)], w);
  }
  const rowY = [TOP]; for (let r = 1; r <= NROWS; r++) rowY[r] = rowY[r - 1] + rowH[r - 1];
  const colX = [24]; for (let c = 1; c < NCOLS; c++) colX[c] = colX[c - 1] + colW[c - 1] + CGAP;
  const box = {};
  for (let i = 0; i < N; i++) {
    const c = COL(i), r = ROW[i], cx = colX[c] + colW[c] / 2, { w, h } = sizes[i];
    const y = expanded.has(i) ? rowY[r] : rowY[r] + (rowH[r] - 14 - h) / 2;
    box[i] = { x: cx - w / 2, y, w, h, cx };
  }
  box[-1] = { x: box[0].cx - 22, y: Math.max(20, box[0].y - 40), w: 44, h: 22, cx: box[0].cx };
  const bottom = Math.max(...Object.values(box).map(b => b.y + b.h));
  return { box, W: colX[NCOLS - 1] + colW[NCOLS - 1] + 30, H: bottom + 24, colX, colW, rowY };
}
function portY(i, box) { return box.y + (expanded.has(i) ? 26 : box.h / 2); }
function edgePath(a, b, k, nIn) {
  const A = geo.box[a], B = geo.box[b];
  if (a < 0 || COL(a) === COL(b)) {
    if (B.y > A.y) return `M${A.cx},${A.y + A.h} L${B.cx},${B.y - 2}`;
    return `M${A.cx},${A.y} L${B.cx},${B.y + B.h + 2}`;
  }
  const sy = portY(a, A);
  const ty = b === HEAD && !expanded.has(HEAD) ? B.y + 46 + k * 20 : portY(b, B) + (nIn > 1 ? (k - (nIn - 1) / 2) * 10 : 0);
  const xm = B.x - 14 - k * 9;
  return `M${A.x + A.w},${sy} L${xm},${sy} L${xm},${ty} L${B.x - 2},${ty}`;
}

/* ---------- 左図の中間画像表示トグル ---------- */
const LAYER_GROUPS = COLS.slice(0, -1).map((title, c) => ({
  name: title.replace(/\s*\(.*\)$/, "").replace(/^NECK · /, "").replace(/^BACKBONE.*/, "Backbone").replace(/^ENCODER.*/, "Encoder"),
  ids: [...Array(HEAD).keys()].filter(i => COL(i) === c),
})).filter(g => g.ids.length);
function updateLayerVisBtn() {
  const btn = $("layer-vis-btn");
  btn.textContent = `画像表示 ${HEAD - hiddenImgs.size}/${HEAD}`;
  btn.classList.toggle("filtered", hiddenImgs.size > 0 && !layerDrawerOpen);
  btn.classList.toggle("active", layerDrawerOpen);
  btn.setAttribute("aria-expanded", String(layerDrawerOpen));
}
function toggleLayerDrawer(open) {
  layerDrawerOpen = open ?? !layerDrawerOpen;
  $("layer-drawer").hidden = !layerDrawerOpen;
  updateLayerVisBtn();
  if (layerDrawerOpen) renderLayerDrawer();
}
function renderLayerDrawer() {
  $("layer-groups").innerHTML = LAYER_GROUPS.map((g, gi) => {
    const allOff = g.ids.every(i => hiddenImgs.has(i));
    const chips = g.ids.map(i => `<button type="button" class="lv-chip fam-${famOf(i)}${hiddenImgs.has(i) ? " off" : ""}" data-lvis="${i}" title="L${i} ${esc(NAME[i])} の画像を ON/OFF"><b>L${i}</b>${esc(NAME[i])}</button>`).join("");
    return `<div class="lg-row"><button type="button" class="lg-head${allOff ? " off" : ""}" data-lgrp="${gi}" title="${g.name} の画像をまとめて切替">${g.name}</button><div class="lg-chips">${chips}</div></div>`;
  }).join("");
}
function toggleLayerImg(i, hide) {
  if (i < 0 || i >= HEAD) return;
  const wantHide = hide ?? !hiddenImgs.has(i);
  if (wantHide) hiddenImgs.add(i); else hiddenImgs.delete(i);
  if (layerDrawerOpen) renderLayerDrawer();
  renderDiagram();
}
function applyLayerPreset(kind) {
  hiddenImgs.clear();
  const detIds = inputsOf(HEAD), bbIds = LAYER_GROUPS[0].ids;
  const keeps = { key: new Set([0, 1, 4, 6, bbIds[bbIds.length - 1], ...detIds]), det: new Set(detIds), backbone: new Set(bbIds), none: new Set() };
  if (kind in keeps) for (let i = 0; i < HEAD; i++) if (!keeps[kind].has(i)) hiddenImgs.add(i);
  if (layerDrawerOpen) renderLayerDrawer();
  renderDiagram();
}

const svgThumb = {};
function renderDiagram() {
  geo = layout();
  updateLayerVisBtn();
  const G = geo, el = $("canvas");
  let s = `<defs><marker id="ar" viewBox="0 0 8 8" refX="7.5" refY="4" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,0 L8,4 L0,8 z" class="arrow"/></marker>
    <marker id="ars" viewBox="0 0 8 8" refX="7.5" refY="4" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,0 L8,4 L0,8 z" class="arrow-skip"/></marker></defs>`;
  const inCol = c => [...Array(N).keys()].filter(i => COL(i) === c);
  COLS.forEach((t, c) => {
    const top = Math.min(...inCol(c).map(i => G.box[i].y)), bot = Math.max(...inCol(c).map(i => G.box[i].y + G.box[i].h));
    s += `<text class="col-title" x="${G.colX[c] + G.colW[c] / 2}" y="14" text-anchor="middle">${t}</text>`;
    s += `<rect class="group-box" x="${G.colX[c] - 12}" y="${top - 12}" width="${G.colW[c] + 24}" height="${bot - top + 24}" rx="9"/>`;
  });
  for (let i = 0; i < N; i++) {
    const ins = inputsOf(i);
    ins.forEach((j, k) => {
      const skip = j >= 0 && COL(j) !== COL(i);
      s += `<path class="edge${skip ? " skip" : ""}" d="${edgePath(j, i, k, ins.length)}" marker-end="url(#${skip ? "ars" : "ar"})"/>`;
    });
  }
  const tagged = new Set();
  for (let i = 0; i < N; i++) for (const j of inputsOf(i)) if (j >= 0 && COL(j) !== COL(i) && !tagged.has(j)) {
    tagged.add(j); const A = G.box[j];
    s += `<text class="tag" x="${A.x + A.w + 4}" y="${portY(j, A) - 4}">${vname(j)}</text>`;
  }
  const X = G.box[-1];
  s += `<g class="node io fam-structure${sel.layer === -1 ? " lit" : ""}" data-l="-1"><title>入力画像 x</title><rect class="face" x="${X.x}" y="${X.y}" width="${X.w}" height="${X.h}" rx="11"/><text class="io-t" x="${X.cx}" y="${X.y + 15}" text-anchor="middle">x</text></g>`;
  s += `<text class="tag" x="${X.x + X.w + 6}" y="${X.y + 14}">(1,3,${IMGSZ},${IMGSZ})</text>`;
  for (let i = 0; i < N; i++) s += expanded.has(i) ? subSVG(i) : nodeSVG(i);
  el.innerHTML = `<svg class="dg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${G.W} ${G.H}">${s}</svg>`;
  fit();
  $("collapse-all").hidden = !expanded.size;
  $("expand-all").hidden = expanded.size >= N;
  const cd = clsData(), dc = $("diag-cls");
  if (cd) { dc.hidden = false; dc.innerHTML = `<span class="det-dot" style="background:${CLS_COLOR(cd.name)}"></span>${esc(cd.name)} で表示中 ×`; }
  else dc.hidden = true;
  for (const im of el.querySelectorAll("image[data-thumb]")) {
    const i = +im.dataset.thumb, src = layerMapSrc(i), k = thumbKey(i);
    if (!svgThumb[k]) colorURL(src).then(u => { if (layerMapSrc(i) === src) { svgThumb[k] = u; im.setAttribute("href", u); } });
  }
}
function fit() {
  const el = $("canvas"), svg = el.querySelector("svg"); if (!svg || !geo) return;
  const avail = Math.max(0, el.offsetWidth - 36);
  zoom = Math.min(1, Math.max(0.6, avail / geo.W));
  svg.setAttribute("width", Math.floor(geo.W * zoom));
  svg.setAttribute("height", Math.floor(geo.H * zoom));
}
new ResizeObserver(() => fit()).observe($("pane-left"));
function markDiagram() {
  for (const n of $("canvas").querySelectorAll(".node")) {
    const l = +n.dataset.l, u = n.dataset.u !== undefined ? +n.dataset.u : null;
    n.classList.toggle("lit", !n.classList.contains("pin") && l === sel.layer && u === sel.unit);
  }
}
function nodeSVG(i) {
  const b = geo.box[i], lit = sel.layer === i && sel.unit === null ? " lit" : "", [, C, H, W] = outShape(i);
  const showIm = hasImg(i), noImgCls = i < HEAD && !showIm ? " no-img" : "";
  let s = `<g class="node fam-${famOf(i)}${lit}${noImgCls}" data-l="${i}"><title>${esc(spec(i))}（ダブルクリックで中身を展開）</title>`;
  s += `<rect class="face" x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" rx="5"/>`;
  s += `<text class="lidx" x="${b.x + 6}" y="${b.y + 12}">L${i}</text>`;
  if (i < HEAD) s += `<text class="hide-btn" data-toggle-img="${i}" x="${b.x + b.w - 22}" y="${b.y + 13}" text-anchor="end"><title>${showIm ? "この層の画像を非表示にする" : "この層の画像を表示する"}</title>${showIm ? "◫×" : "◫+"}</text>`;
  s += `<text class="exp" data-exp="${i}" x="${b.x + b.w - 7}" y="${b.y + 14}" text-anchor="end">⊞</text>`;
  if (i < HEAD) {
    const cin = inputsOf(i).reduce((a, j) => a + outShape(j)[1], 0), k = thumbKey(i), ts = thumbSize;
    if (!showIm) {
      s += `<text class="label" x="${b.cx}" y="${b.y + 20}" text-anchor="middle">${esc(NAME[i])}</text>`;
      s += `<text class="sub-l" x="${b.cx}" y="${b.y + 34}" text-anchor="middle">${cin}→${C} · ${H}×${W}</text>`;
    } else if (nodeDims().stack) {
      s += `<text class="label" x="${b.cx}" y="${b.y + 14}" text-anchor="middle">${esc(NAME[i])}</text>`;
      s += `<image data-thumb="${i}" x="${b.cx - ts / 2}" y="${b.y + 21}" width="${ts}" height="${ts}" href="${svgThumb[k] || layerMapSrc(i)}" preserveAspectRatio="none"/>`;
      s += `<text class="sub-l" x="${b.cx}" y="${b.y + 21 + ts + 14}" text-anchor="middle">${cin}→${C} · ${H}×${W}</text>`;
    } else {
      const tx = b.x + (7 + ts + 6 + b.w - 6) / 2, cy = b.y + 16 + ts / 2;
      s += `<image data-thumb="${i}" x="${b.x + 7}" y="${b.y + 16}" width="${ts}" height="${ts}" href="${svgThumb[k] || layerMapSrc(i)}" preserveAspectRatio="none"/>`;
      s += `<text class="label" x="${tx}" y="${cy - 4}" text-anchor="middle">${esc(NAME[i])}</text>`;
      s += `<text class="sub-l" x="${tx}" y="${cy + 11}" text-anchor="middle">${cin}→${C} · ${H}×${W}</text>`;
    }
  } else {
    s += `<text class="label" x="${b.cx}" y="${b.y + 30}" text-anchor="middle">${esc(NAME[i])}</text>`;
    if (TASK === "classify" && D.cls) {
      const top1 = D.cls.top[0];
      [`GlobalAvgPool → 1280`, `Linear → ${D.cls.nc} classes`, `Top-1: ${top1.name} (${(top1.prob * 100).toFixed(1)}%)`].forEach((t, k) => {
        s += `<text class="sub-l" x="${b.cx}" y="${b.y + 50 + k * 20}" text-anchor="middle">${esc(t)}</text>`;
      });
      s += `<text class="sub-l" x="${b.cx}" y="${b.y + 110}" text-anchor="middle">→ ${tup(D.out_shape)} Softmax</text>`;
    } else if (TASK === "depth" && D.depth) {
      ["P3/8 + P4/16 + P5/32 融合", `ConvTranspose ↑2 (${D.depth.H}×${D.depth.W})`, `深度 ${D.depth.min}–${D.depth.max}m`].forEach((t, k) => {
        s += `<text class="sub-l" x="${b.cx}" y="${b.y + 50 + k * 20}" text-anchor="middle">${esc(t)}</text>`;
      });
      s += `<text class="sub-l" x="${b.cx}" y="${b.y + 110}" text-anchor="middle">→ ${tup(D.out_shape)} Depth</text>`;
    } else if (TASK === "sem" && D.sem) {
      const t2 = D.sem.shares.slice(0, 2).map(x => `${x.name} ${Math.round(x.pct)}%`).join(" · ");
      [`P3 80×80 → ${D.sem.nc} クラス`, "ピクセル単位分類", t2].forEach((t, k) => {
        s += `<text class="sub-l" x="${b.cx}" y="${b.y + 50 + k * 20}" text-anchor="middle">${esc(t)}</text>`;
      });
      s += `<text class="sub-l" x="${b.cx}" y="${b.y + 110}" text-anchor="middle">→ ${tup(D.out_shape)} ArgMax</text>`;
    } else if (TASK === "rtdetr") {
      ["P3/8 · P4/16 · P5/32", "6 層 Deformable Decoder", "300 クエリ · NMS 不要"].forEach((t, k) => {
        s += `<text class="sub-l" x="${b.cx}" y="${b.y + 50 + k * 20}" text-anchor="middle">${t}</text>`;
      });
      s += `<text class="sub-l" x="${b.cx}" y="${b.y + 110}" text-anchor="middle">→ ${tup(D.out_shape)} · ${D.boxes.length} 検出</text>`;
    } else {
      ["P3/8 · 80×80 · 小", "P4/16 · 40×40 · 中", "P5/32 · 20×20 · 大"].forEach((t, k) => { s += `<text class="sub-l" x="${b.cx}" y="${b.y + 50 + k * 20}" text-anchor="middle">${t}</text>`; });
      const foot = TASK === "seg" ? "→ (1,116,8400) + 32 masks" : TASK === "pose" ? "→ (1,56,8400) · 17 kpts" : "→ (1,84,8400) → NMS";
      s += `<text class="sub-l" x="${b.cx}" y="${b.y + 110}" text-anchor="middle">${foot}</text>`;
    }
  }
  return s + "</g>";
}
function subSVG(i) {
  const b = geo.box[i], S = subLayout(i), units = unitsOf(i), ox = b.x, oy = b.y;
  let s = `<g class="fam-${famOf(i)}"><rect class="outer" x="${ox}" y="${oy}" width="${b.w}" height="${b.h}" rx="9" data-l="${i}"/>`;
  s += `<text class="outer-head" x="${ox + 10}" y="${oy + 17}">L${i} · ${gran === "onnx" ? `ONNX (${units.length} ops)` : `self.model[${i}]`} · ${esc(spec(i))}</text>`;
  s += `<text class="outer-close" data-exp="${i}" x="${ox + b.w - 10}" y="${oy + 17}" text-anchor="end">⊟ 閉じる</text></g>`;
  const P = (p, end) => end ? [ox + p.cx, oy + p.y - 2] : [ox + p.cx, oy + p.y + p.h];
  const curve = (a, c) => { const my = (a[1] + c[1]) / 2; return `M${a[0]},${a[1]} C${a[0]},${my} ${c[0]},${my} ${c[0]},${c[1]}`; };
  const bow = (a, c, n) => { const o = 30 + n * 12; return `M${a[0]},${a[1]} C${a[0] - o},${a[1] + 24} ${c[0] - o},${c[1] - 24} ${c[0]},${c[1]}`; };
  units.forEach((u, k) => {
    const to = P(S.pos.u[k], true); let nb = 0;
    u.srcs.forEach(j => {
      const from = P(S.pos.u[j]), far = S.pos.u[k].y - S.pos.u[j].y > SH + SGY + 1;
      s += `<path class="edge sub" d="${far && Math.abs(from[0] - to[0]) < SW / 2 ? bow(from, to, nb++) : curve(from, to)}" marker-end="url(#ar)"/>`;
    });
    u.ext.forEach(e => { s += `<path class="edge sub" d="${curve(P(S.pos.io[e]), to)}" marker-end="url(#ar)"/>`; });
  });
  for (const n of S.ins) {
    const p = S.pos.io[n], j = n === "x" ? -1 : +n.slice(1);
    s += `<g class="node io pin fam-structure" data-l="${j}"><title>${n}: ${j < 0 ? "入力画像" : "L" + j + " の出力"}</title><rect class="face" x="${ox + p.x + 28}" y="${oy + p.y + 3}" width="${p.w - 56}" height="${p.h - 6}" rx="13"/>`;
    s += `<text class="ulabel" x="${ox + p.cx}" y="${oy + p.y + 16}" text-anchor="middle">${n}</text><text class="ushape" x="${ox + p.cx}" y="${oy + p.y + 27}" text-anchor="middle">${outShape(j).slice(1).join("×")}</text></g>`;
  }
  units.forEach((u, k) => {
    const p = S.pos.u[k], lit = sel.layer === i && sel.unit === k ? " lit" : "", last = (u.isOut || k === units.length - 1) ? " last" : "";
    const lhs = u.lhs.includes(",") ? u.lhs.replace(/_0,.*$/, "_*") : u.lhs;
    s += `<g class="node unit fam-${UFAM[u.kind] || "structure"}${lit}${last}" data-l="${i}" data-u="${k}"><title>${esc(u.lhs + " = " + u.rhs)}</title>`;
    s += `<rect class="face" x="${ox + p.x}" y="${oy + p.y}" width="${p.w}" height="${p.h}" rx="${u.kind === "conv" || u.kind === "convtranspose" ? 4 : 14}"/>`;
    s += `<text class="ulabel" x="${ox + p.cx}" y="${oy + p.y + 14}" text-anchor="middle">${esc(unitLabel(u))}</text>`;
    s += `<text class="ushape" x="${ox + p.cx}" y="${oy + p.y + 27}" text-anchor="middle">${esc(lhs)} · ${dimsShort(u.out)}</text></g>`;
  });
  return s;
}

/* ================= コード ================= */
const PAD1 = 40, PAD2 = 46;
function hl(t) {
  const h = t.indexOf("#"), code = h < 0 ? t : t.slice(0, h), cm = h < 0 ? "" : t.slice(h);
  const c = esc(code).replace(/(\b(?:def|class|return|import|as|self)\b)|(\b(?:F|torch|nn|onnx)\.\w+|\.(?:chunk|split|view|reshape|transpose|permute|flatten|contiguous|softmax|unsqueeze|sigmoid)(?=\())|(\b(?:x\d*(?:_\d+)?|o\d+(?:_\d+)?)\b)/g,
    (m, k, f, x) => k ? `<span class="k">${k}</span>` : f ? `<span class="f">${f}</span>` : `<span class="v">${x}</span>`);
  return c + (cm ? `<span class="c">${esc(cm)}</span>` : "");
}
const pad = (s, n) => s.length >= n ? s + "  " : s + " ".repeat(n - s.length);
function codeLines() {
  const L = [], add = (text, o = {}) => L.push({ text, ...o });
  const SEC = { [HEAD]: `Head (L${HEAD}): ${NAME[HEAD]}` };
  LAYER_GROUPS.forEach((g, gi) => { SEC[g.ids[0]] = `${COLS[gi]}`; });
  add(`# ${META.title} の計算モデル: ultralytics 順伝播を層ごとに書き下したもの`, { plain: 1 });
  add(`# パラメータ ${fmt(D.total_params)} 個 · 行末の ⊞ か行のダブルクリックで、その層を ${gran === "onnx" ? `ONNX 原始演算 (${ONNX_FILE})` : "PyTorch の演算"} に展開`, { plain: 1 });
  add(`import torch, torch.nn.functional as F`, { plain: 1 });
  add(``, { plain: 1 });
  add(`class ${META.title.replace(/[^A-Za-z0-9_]/g, "_")}(nn.Module):`, { plain: 1 });
  add(`    def forward(self, x):                   # x: (1,3,${IMGSZ},${IMGSZ}) RGB 0〜1, letterbox 済み`, { layer: -1 });
  for (let i = 0; i < N; i++) {
    if (SEC[i]) add(`        # === ${SEC[i]} ===`, { plain: 1 });
    const ins = inputsOf(i).map(vname), arg = ins.length > 1 ? `[${ins.join(", ")}]` : ins[0], ex = expanded.has(i);
    add(pad(`        x${i} = self.model[${i}](${arg})`, PAD1) + pad(`# L${i} ${spec(i)}`, PAD2) + `→ ${tup(outShape(i))}`, { layer: i, head: ex, tg: ex ? "⊟" : "⊞" });
    if (ex) {
      const us = unitsOf(i);
      const subHead = gran === "onnx"
        ? `            # ── L${i} の ONNX 演算グラフ（${us.length} ops · ${ONNX_FILE} 準拠）──`
        : `            # ── self.model[${i}] の中身（重みの名前は self.model[${i}] からの相対）──`;
      add(subHead, { layer: i, sub: 1 });
      us.forEach((u, k) => add(pad(`            ${u.lhs} = ${u.rhs}`, 64) + `# ${u.cmt ? u.cmt + " " : ""}→ ${shapeTxt(u.out)}`, { layer: i, unit: k, sub: 1 }));
    }
  }
  const retCmt = TASK === "seg" ? "(1,116,8400), (1,32,160,160) → NMS & マスク合成"
    : TASK === "pose" ? "(1,56,8400) → NMS & 17 キーポイント骨格"
    : TASK === "classify" ? `${tup(D.out_shape)} → ImageNet ${NC} クラス Softmax 確率`
    : TASK === "depth" ? `${tup(D.out_shape)} → ピクセルごとの推定深度マップ`
    : TASK === "sem" ? `${tup(D.out_shape)} → Cityscapes ${NC} クラスピクセル分類`
    : TASK === "rtdetr" ? `${tup(D.out_shape)} → 300 クエリ直接検出（NMS 不要）`
    : "(1,84,8400) → NMS（conf 0.25, IoU 0.7）で箱にする";
  add(`        return x${HEAD}                          # ${retCmt}`, { layer: HEAD });
  return L;
}
function renderCode(scroll = true) {
  let n = 0, sn = 0, html = "";
  for (const l of codeLines()) {
    const no = l.sub ? `${n}.${++sn}` : (sn = 0, ++n);
    const isSel = !l.plain && sel.layer === l.layer && (l.unit === undefined ? sel.unit === null && !l.sub : sel.unit === l.unit);
    const cls = [l.plain ? "plain" : "", l.sub ? "sub" : "", l.head ? "head" : "", isSel ? "sel" : ""].filter(Boolean).join(" ");
    html += `<div class="${cls}"${l.layer !== undefined ? ` data-l="${l.layer}"` : ""}${l.unit !== undefined ? ` data-u="${l.unit}"` : ""}><span class="no">${no}</span><code>${hl(l.text)}</code>${l.tg ? ` <span class="tg" data-exp="${l.layer}" title="${l.tg === "⊞" ? (gran === "onnx" ? "この層を ONNX の演算に展開" : "この層を PyTorch の演算に展開") : "折りたたむ"}">${l.tg}</span>` : ""}</div>`;
  }
  $("code-pre").innerHTML = html;
  if (scroll) { const s = $("code-pre").querySelector(".sel"); if (s) s.scrollIntoView({ block: "nearest" }); }
}

/* ================= 値（右下） ================= */
const CLS_UNITS = {};
OPS[HEAD].units.forEach((u, k) => {
  if (u.kind === "sigmoid" && Array.isArray(u.out) && u.out[1] === NC) CLS_UNITS[k] = [0, 1, 2];
  else if (u.kind === "conv" && u.ops[0] && !u.ops[0].path.endsWith(".conv") && Array.isArray(u.out) && u.out[1] === NC) {
    const li = [80, 40, 20].indexOf(u.out[2]);
    if (li >= 0) CLS_UNITS[k] = [li];
  }
});
function segCoeffSVG(box) {
  const mc = box.mc || [], W = 310, H = 92, mx = Math.max(0.5, ...mc.map(Math.abs)), mid = 48, bw = W / mc.length;
  let s = `<line x1="0" y1="${mid}" x2="${W}" y2="${mid}" stroke="var(--rule)" stroke-width="1"/>`;
  mc.forEach((v, k) => {
    const h = Math.abs(v) / mx * 36, y = v >= 0 ? mid - h : mid, col = v >= 0 ? "var(--ff)" : "var(--router)";
    s += `<rect x="${(k * bw + 1).toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(2, bw - 2).toFixed(1)}" height="${Math.max(1, h).toFixed(1)}" fill="${col}" opacity="0.85"><title>proto ${k}: ${v >= 0 ? "+" : ""}${v.toFixed(3)}</title></rect>`;
  });
  s += `<text x="0" y="10">正の係数 (青) / 負の係数 (橙) · 最大 |c|=${mx.toFixed(2)}</text><text x="0" y="${H - 2}">P0</text><text x="${W}" y="${H - 2}" text-anchor="end">P31</text>`;
  return `<div class="t">マスク係数 32ch（${esc(box.name)} ${box.conf.toFixed(2)}）</div><svg width="${W}" height="${H}">${s}</svg>`;
}
function renderValues() {
  const body = $("val-body");
  $("mode-sel").classList.toggle("active", mode === "sel"); $("mode-all").classList.toggle("active", mode === "all");
  if (mode === "all") return renderAll(body);
  const i = sel.layer, cd = clsData(), fBoxes = filteredBoxes();
  const cardTitle = cd ? `入力 · ch${cd.id} ${esc(cd.name)}（${fBoxes.length ? fBoxes.length + "個" : fmtScore(cd.maxscore)}）` : `入力画像${D.boxes.length ? " + 検出結果" : ""}`;
  const heatBtn = cd ? `L${i} の ${esc(cd.name)} 寄与を重ねる` : `L${i} の反応を重ねる`;
  const inferTip = META.canInfer ? "<br>画像をドロップ・貼り付けしても差し替えられる（全層をブラウザで再計算）" : "";
  const card = `<div class="input-card" id="input-card"><div class="card-head"><span class="card-title">${cardTitle}</span><span class="card-shape">(1,3,${IMGSZ},${IMGSZ})</span></div>
    <canvas id="in-canvas" width="640" height="640"></canvas>
    <div class="mini-row"><button type="button" class="mini${showHeat && i >= 0 && i < HEAD ? "" : " active"}" data-heat="0">入力と検出</button>${i >= 0 && i < HEAD ? `<button type="button" class="mini${showHeat ? " active" : ""}" data-heat="1">${heatBtn}</button>` : ""}</div>
    <div class="tip">${esc(D.source)} · 元 ${D.orig[0]}×${D.orig[1]}${inferTip}</div></div>`;
  let d = "";
  if (sel.unit !== null) d = unitDetail(i, sel.unit);
  else {
    const ins = i >= 0 ? inputsOf(i) : [];
    d += `<div class="hdr fam-${famOf(i)}"><span class="badge">${i < 0 ? "入力 x" : `L${i} · ${typ(i)}`}</span>${i >= 0 ? `<span class="spec">${esc(spec(i))}</span>` : ""}`;
    if (i >= 0) d += `<button type="button" class="act-btn" data-exp="${i}">${expanded.has(i) ? "⊟ 展開を閉じる" : (gran === "onnx" ? `⊞ ONNX の演算に展開 (${ONNX_OPS[i].units.length} ops)` : `⊞ PyTorch の演算に展開 (${OPS[i].units.length} units)`)}</button>`;
    const hp = HEAD_PAGES[META.id];
    if (i === HEAD && hp) d += `<a class="act-btn" href="${hp[0]}" style="text-decoration:none;display:inline-flex;align-items:center">${hp[1]}</a>`;
    d += `</div><div class="formula">${i >= 0 ? `入力 ${ins.map(j => `${vname(j)} ${tup(outShape(j))}`).join(" + ")} → ` : ""}出力 ${tup(outShape(i))}${i >= 0 ? ` · ${fmt(paramsOf(i))} params` : ""}</div>`;
    d += `<p class="desc">${descOf(i)}</p>`;
    if (i >= 0) {
      const us = usersOf(i);
      d += `<div class="strip">中身 (${gran === "onnx" ? "ONNX" : "PyTorch"}): ${unitsOf(i).map(u => esc(unitLabel(u))).join(" → ")}</div>`;
      d += `<div class="formula">${ROLE[i] ? ROLE[i] + " · " : ""}${us.length ? `この出力を使う層: ${us.map(j => "L" + j).join(", ")}` : "最終出力"}</div>`;
    }
    if (NOTES[i]) d += `<div class="note">${NOTES[i]}</div>`;
    d += tensorsOf(i);
  }
  body.innerHTML = `<div class="val-layout">${card}<div class="detail">${d}</div></div>`;
  fillValues();
}
function tensorsOf(i) {
  let d = "";
  const cd = clsData();
  if (i >= 0 && i < HEAD) {
    const l = D.layers[i];
    if (cd) {
      const cl = cd.layers[i], mLabel = cd.method === "hirescam" ? "HiResCAM" : "空間相関重み付け";
      d += `<div class="sec">L${i} の出力 ${tup(outShape(i))} · 「${esc(cd.name)}」に対する寄与（${mLabel}）</div>`;
      if (cl.active) {
        d += `<div class="tensors"><div class="tbox"><div class="t">ch${cd.id} ${esc(cd.name)} 寄与マップ</div>${canv(`data-mean="${i}"`, 132)}</div>`;
        d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-cam-ov="${i}"`, 132)}</div>`;
        const noImg = [];
        cl.ch.forEach((c, k) => {
          const pctTxt = c.share ? ` · ${Math.max(1, Math.round(c.share * 100))}%` : "";
          if (chImg(i, c)) d += `<div class="tbox"><div class="t">ch ${c.idx}${pctTxt}</div>${canv(`data-ch="${i},${k}"`, 84)}</div>`;
          else noImg.push(`ch ${c.idx}${pctTxt}`);
        });
        d += `</div>`;
        if (noImg.length) d += `<div class="ch-list"><span class="formula" style="align-self:center">寄与上位チャンネル:</span>${noImg.map(t => `<span class="ch-tag">${esc(t)}</span>`).join("")}</div>`;
        d += `<div class="formula">${esc(cd.targetInfo)}。${cd.method === "hirescam" ? "勾配 × 活性値（<code>ReLU(Σ ∂y/∂A · A)</code>）で寄与を計算し、寄与が大きい順にチャンネルを表示。" : "出力のクラス確信度マップとの空間相関が大きいチャンネルで重み付けして表示（ブラウザ推論では逆伝播なしの近似）。"}</div>`;
      } else {
        d += `<div class="note">「${esc(cd.name)}」の最大反応アンカーは L${i} の出力を経由しないため、この層からの寄与は 0 です（${esc(cd.targetInfo)}）。</div>`;
        d += `<div class="tensors"><div class="tbox"><div class="t">参考: 全 ${l.C}ch の |値| 平均</div>${canv(`data-raw-mean="${i}"`, 132)}</div></div>`;
      }
    } else {
      d += `<div class="sec">L${i} の出力 ${tup(outShape(i))} · ${D.sample ? esc(D.source) : "読み込んだ画像"}で実際に計算した値</div><div class="tensors">`;
      d += `<div class="tbox"><div class="t">全 ${l.C}ch の |値| 平均</div>${canv(`data-mean="${i}"`, 132)}</div>`;
      l.ch.forEach((c, k) => { d += `<div class="tbox"><div class="t">ch ${c.idx}</div>${canv(`data-ch="${i},${k}"`, 84)}</div>`; });
      d += `</div><div class="formula">ばらつき（標準偏差）が大きい順に 8 チャンネル。明るいほど値が大きい。</div>`;
    }
  }
  if (ATTN_LAYER !== null && i === ATTN_LAYER && activeAttn()) {
    const at = activeAttn();
    d += `<div class="sec">自己注意の重み: 「${esc(at.qname)}」の中心のマス（白枠）が、${at.H * at.W} マスのどこを見ているか</div><div class="tensors">`;
    for (let h = 0; h < at.heads; h++) d += `<div class="tbox"><div class="t">head ${h} · softmax(q·k/√d)</div>${canv(`data-attn="${h}"`, 168)}</div>`;
    d += `</div>`;
  }
  if (i === HEAD) {
    if (TASK === "classify" && D.cls) {
      d += `<div class="sec">ImageNet ${D.cls.nc} クラス予測 Top-${D.cls.top.length}（クリックでそのクラスの HiResCAM を全層で表示）</div><div class="prob-list">`;
      const mxP = Math.max(0.01, D.cls.top[0].prob);
      for (const t of D.cls.top) {
        const w = Math.max(2, Math.round(t.prob / mxP * 100));
        d += `<div class="prob-row${selCls === t.id ? " active" : ""}" data-pick-cls="${t.id}" title="クリックで #${t.id} ${esc(t.name)} の HiResCAM を表示"><span class="pn">#${t.id} ${esc(t.name)}</span><span class="pb"><i style="width:${w}%"></i></span><span class="pv">${(t.prob * 100).toFixed(1)}%</span></div>`;
      }
      d += `</div><div class="formula">Softmax 後の上位確率。クラスをクリックすると、Backbone L0–L${HEAD - 1} のどの領域がその予測に寄与したかを HiResCAM で確認できます。</div>`;
    } else if (TASK === "depth" && D.depth) {
      const dp = D.depth;
      d += `<div class="sec">単眼深度推定マップ ${tup(D.out_shape)}（近距離が明るい逆深度 1/d と生深度 d）</div><div class="tensors">`;
      d += `<div class="tbox"><div class="t">逆深度 1/d（近いほど明るい）</div>${canv(`data-depth-inv="1"`, 170)}</div>`;
      d += `<div class="tbox"><div class="t">元画像 + 逆深度重ね合わせ</div>${canv(`data-depth-ov="1"`, 170)}</div>`;
      d += `<div class="tbox"><div class="t">生深度 d（遠いほど明るい）</div>${canv(`data-depth-raw="1"`, 170)}</div>`;
      d += `<div class="tbox dfl">${histSVG(dp.stats, "推定深度 d の分布", 170)}</div></div>`;
      d += `<div class="formula">min=${dp.min} · median=${dp.median} · mean=${dp.mean} · max=${dp.max} · std=${dp.std}（出力解像度 ${dp.H}×${dp.W}）</div>`;
    } else if (TASK === "sem" && D.sem) {
      d += `<div class="sec">Cityscapes ${D.sem.nc} クラス セマンティックセグメンテーション（${D.sem.H}×${D.sem.W}）</div><div class="tensors">`;
      d += `<div class="tbox"><div class="t">クラス色分けマスク</div>${canv(`data-sem-mask="1"`, 180)}</div>`;
      d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-sem-ov="1"`, 180)}</div>`;
      if (cd && cd.probImg) d += `<div class="tbox"><div class="t">ch${cd.id} ${esc(cd.name)} 確率マップ</div>${canv(`data-sem-prob="1"`, 180)}</div>`;
      d += `</div><div class="sec">予測クラス面積割合（クリックでそのクラスの確率マップ &amp; 全層 HiResCAM を表示）</div><div class="prob-list">`;
      const mxPct = Math.max(1, D.sem.shares[0].pct);
      for (const sh of D.sem.shares) {
        const w = sh.pct > 0 ? Math.max(2, Math.round(sh.pct / mxPct * 100)) : 0;
        d += `<div class="prob-row${selCls === sh.id ? " active" : ""}" data-pick-cls="${sh.id}" title="クリックで ${esc(sh.name)} の HiResCAM を表示"><span class="sem-swatch" style="background:${sh.color}"></span><span class="pn">${sh.id}: ${esc(sh.name)}</span><span class="pb"><i style="width:${w}%;background:${sh.color}"></i></span><span class="pv">${sh.pct.toFixed(1)}%</span></div>`;
      }
      d += `</div>`;
    } else if (TASK === "rtdetr" && D.rtdetr) {
      const fCands = filteredCands(), fBoxes = filteredBoxes();
      d += renderClassQuickBar(D, selCls);
      d += `<div class="sec">RT-DETR 300 オブジェクトクエリ直接検出（NMS 不要 · conf ≥ 0.35: ${fBoxes.length} 個 / conf ≥ 0.15: ${fCands.length} 個）</div><div class="tensors">`;
      d += `<div class="tbox"><div class="t">クエリ候補 ${fCands.length} 個 (≥0.15)</div>${canv(`id="fig-cand"`, 180)}</div>`;
      d += `<div class="tbox"><div class="t">検出結果 ${fBoxes.length} 個 (≥0.35, NMSなし)</div>${canv(`id="fig-final"`, 180)}</div>`;
      d += `<div class="tbox dfl">${histSVG(D.rtdetr.scoreStats, "全 300 クエリの確信度分布", 170)}</div>`;
      const listHtml = fBoxes.length
        ? fBoxes.slice(0, 12).map(b => `<div class="det-item${selCls === b.cls ? " active" : ""}" data-pick-cls="${b.cls}"><span class="det-dot" style="background:${CLS_COLOR(b.name)}"></span>${esc(b.name)} <b>${b.conf.toFixed(3)}</b><span style="color:var(--muted)">[${b.xyxy.map(Math.round).join(", ")}]</span></div>`).join("")
        : `<div class="formula">確信度 0.35 以上のクエリなし</div>`;
      d += `<div class="det-list" style="flex:1;min-width:190px">${listHtml}</div></div>`;
      d += `<div class="sec">上位オブジェクトクエリ（全 ${D.rtdetr.numQueries} クエリ中 Top-${D.rtdetr.topQueries.length}）</div><div class="prob-list">`;
      for (const q of D.rtdetr.topQueries.slice(0, 10)) {
        d += `<div class="prob-row${selCls === q.cls ? " active" : ""}" data-pick-cls="${q.cls}"><span class="pn">Q#${q.q} · ${esc(q.name)}</span><span class="pb"><i style="width:${Math.round(q.conf * 100)}%;background:${CLS_COLOR(q.name)}"></i></span><span class="pv">${q.conf.toFixed(3)}</span></div>`;
      }
      d += `</div>`;
    } else {
    const lvs = activeLevels(), fCands = filteredCands(), fBoxes = filteredBoxes(), f = activeDfl();
    d += renderClassQuickBar(D, selCls);
    d += `<div class="sec">${cd ? `クラス ch ${cd.id}「${esc(cd.name)}」の確信度（sigmoid 後）· 解像度ごと（3 スケール共通基準）` : `クラス（${NC}ch）の最大確信度（sigmoid 後）· 解像度ごと`}</div><div class="tensors">`;
    lvs.forEach((v, k) => { d += `<div class="tbox"><div class="t">P${k + 3}/${v.stride} · ${v.H}×${v.W} · 最大 ${fmtScore(v.maxscore)}</div>${canv(`data-level="${k}"`, 150)}</div>`; });
    d += `</div><div class="sec">NMS${cd ? `（ch ${cd.id}: ${esc(cd.name)}）` : ""}: 確信度 0.25 以上の候補 ${fCands.length} 個 → 重なりを除いて ${fBoxes.length} 個</div><div class="tensors">`;
    d += `<div class="tbox"><div class="t">候補 ${fCands.length} 個</div>${canv(`id="fig-cand"`, 180)}</div><div class="tbox"><div class="t">NMS 後 ${fBoxes.length} 個${TASK === "seg" ? "（+ マスク）" : TASK === "pose" ? "（+ 骨格）" : ""}</div>${canv(`id="fig-final"`, 180)}</div>`;
    const listHtml = fBoxes.length
      ? fBoxes.slice(0, 12).map((b, bi) => `<div class="det-item${selCls === b.cls ? " active" : ""}" data-pick-cls="${b.cls}" title="${selCls === b.cls ? "クリックで全クラスに戻す" : "クリックでこのクラスに絞る"}"><span class="det-dot" style="background:${CLS_COLOR(b.name)}"></span>${esc(b.name)} <b>${b.conf.toFixed(3)}</b><span style="color:var(--muted)">[${b.xyxy.map(Math.round).join(", ")}]</span></div>`).join("")
        + (fBoxes.length > 12 ? `<div class="formula">ほか ${fBoxes.length - 12} 個</div>` : "")
      : `<div class="formula">${cd ? `ch ${cd.id}「${esc(cd.name)}」は確信度 0.25 以上の検出なし（全 8400 マス中の最大確信度 ${fmtScore(cd.maxscore)}）。下の図は最大反応アンカーの予測。` : "確信度 0.25 以上の検出なし"}</div>`;
    d += `<div class="det-list" style="flex:1;min-width:190px">${listHtml}</div></div>`;
    if (TASK === "seg" && D.seg) {
      const idx = Math.min(selInst, Math.max(0, fBoxes.length - 1)), sb = fBoxes[idx];
      d += `<div class="sec">Segment: 32 枚のベースマスク（ProtoNet 160×160）× 32ch マスク係数 → インスタンスマスク</div>`;
      if (fBoxes.length > 1) {
        d += `<div class="cls-quick"><span class="lbl">確認する物体:</span>` + fBoxes.slice(0, 8).map((b, bi) => `<button type="button" class="mini${bi === idx ? " active" : ""}" data-inst="${bi}">#${bi + 1} ${esc(b.name)} (${b.conf.toFixed(2)})</button>`).join("") + `</div>`;
      }
      if (sb && sb.mc) {
        d += `<div class="tensors"><div class="tbox dfl">${segCoeffSVG(sb)}</div><div class="tbox"><div class="t">合成＋切り抜き結果 (#${idx + 1} ${esc(sb.name)})</div>${canv(`id="fig-seg-one" data-inst="${idx}"`, 160)}</div></div>`;
        const ranked = sb.mc.map((v, k) => ({ k, v, a: Math.abs(v) })).sort((p, q) => q.a - p.a);
        const list = showAllProtos ? D.seg.protos.map(p => ({ k: p.idx, v: sb.mc[p.idx] })) : ranked.slice(0, 8);
        d += `<div class="cls-quick" style="margin-top:6px"><span class="lbl">${showAllProtos ? "全 32 枚のベースマスク（P0–P31）" : "寄与が大きいベースマスク上位 8 枚（|係数| 順）"}:</span><button type="button" class="mini" data-toggle-protos="1">${showAllProtos ? "上位 8 枚に戻す" : "全 32 枚を見る"}</button></div>`;
        d += `<div class="proto-grid">` + list.map(p => `<div class="tbox"><div class="t">P${p.k} (${p.v >= 0 ? "+" : ""}${p.v.toFixed(2)})</div>${canv(`data-proto="${p.k}"`, 58)}</div>`).join("") + `</div>`;
      } else {
        d += `<div class="proto-grid">` + D.seg.protos.slice(0, 8).map(p => `<div class="tbox"><div class="t">P${p.idx}</div>${canv(`data-proto="${p.idx}"`, 58)}</div>`).join("") + `</div>`;
      }
    }
    if (TASK === "pose" && D.pose && fBoxes.length) {
      const idx = Math.min(selInst, fBoxes.length - 1), pb = fBoxes[idx], kNames = D.pose.kptNames;
      d += `<div class="sec">Pose: COCO 17 キーポイント骨格（検出 ${fBoxes.length} 人）</div>`;
      if (fBoxes.length > 1) {
        d += `<div class="cls-quick"><span class="lbl">確認する人物:</span>` + fBoxes.map((b, bi) => {
          const vis = (b.kpts || []).filter(k => k[2] >= 0.25).length;
          return `<button type="button" class="mini${bi === idx ? " active" : ""}" data-inst="${bi}">Person #${bi + 1} (${b.conf.toFixed(2)} · ${vis}/17点)</button>`;
        }).join("") + `</div>`;
      }
      if (pb && pb.kpts) {
        d += `<div class="tensors"><div class="tbox"><div class="t">Person #${idx + 1} の骨格</div>${canv(`id="fig-pose-one" data-inst="${idx}"`, 168)}</div>`;
        d += `<div class="kpt-grid" style="flex:1;min-width:240px">` + pb.kpts.map((kp, ki) => {
          const pct = Math.round(kp[2] * 100), col = ki < 5 ? "#38bdf8" : ki < 11 ? "#f59e0b" : "#ec4899";
          return `<div class="kpt-row${kp[2] < 0.25 ? " low" : ""}" title="${kNames[ki]}: (${kp[0]}, ${kp[1]}) conf=${kp[2].toFixed(3)}"><span class="kn">${ki}:${kNames[ki]}</span><span class="kb"><i style="width:${pct}%;background:${col}"></i></span><span class="kv">${kp[2].toFixed(2)}</span></div>`;
        }).join("") + `</div></div>`;
      }
    }
    const boxHdr = f.probs
      ? `DFL: 箱の 4 辺を ${REG_MAX} 段階の確率分布で予測し、期待値を距離にする（${esc(f.cls)} · 確信度 ${fmtScore(f.score)} · P${f.level + 3} のマス (${f.gx}, ${f.gy}) · stride ${f.stride}）`
      : `箱の直接回帰（DFL なし, reg_max=1）: 4 辺の距離を直接予測（${esc(f.cls)} · 確信度 ${fmtScore(f.score)} · P${f.level + 3} のマス (${f.gx}, ${f.gy}) · stride ${f.stride}）`;
    const figLbl = f.probs ? `期待値 × ${f.stride} = 中心からの距離` : `予測値 × ${f.stride} = 中心からの距離`;
    d += `<div class="sec">${boxHdr}</div>`;
    d += `<div class="tensors"><div class="tbox dfl">${dflSVG(f)}</div><div class="tbox"><div class="t">${figLbl}</div>${canv(`id="fig-dfl"`, 180)}</div></div>`;
    }
  }
  if (i === -1) d += `<div class="sec">チャンネルごとの値</div><div class="tensors">${["R", "G", "B"].map((c, k) => `<div class="tbox"><div class="t">x[0, ${k}] (${c})</div>${canv(`data-rgb="${k}"`, 120)}</div>`).join("")}</div>`;
  return d;
}
function onnxUnitDetail(i, k) {
  const us = ONNX_OPS[i].units, u = us[k], isLast = Boolean(u.isOut) || k === us.length - 1;
  let d = `<div class="hdr fam-${UFAM[u.kind] || "structure"}"><span class="badge">L${i} · ${esc(u.onnxOp)}</span><span class="spec">${esc(unitLabel(u))}</span>
    <button type="button" class="act-btn" data-up="${i}">↑ L${i} 全体に戻る</button></div>`;
  d += `<div class="onnx-path">${esc(u.onnxName)}</div>`;
  d += `<div class="codeline">${hl(`${u.lhs} = ${u.rhs}`)}</div>`;
  const srcs = [...u.ext, ...u.srcs.map(j => us[j].lhs)];
  d += `<div class="formula">入力 ${srcs.map(esc).join(", ") || "（定数）"} → 出力 ${shapeTxt(u.out)}${u.params ? ` · ${fmt(u.params)} params` : ""}</div>`;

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
    const st = inp.init && inp.init.stats
      ? `<div class="onnx-stats">min=${inp.init.stats.min} · max=${inp.init.stats.max} · mean=${inp.init.stats.mean} · std=${inp.init.stats.std}</div>`
      : "";
    d += `<tr><td class="fn">IN</td><td><div><b>${esc(inp.name)}</b>${initBadge}</div><div style="color:var(--muted)">${esc(inp.dtype)} ${esc(sh)}</div>${st}</td></tr>`;
  }
  for (const out of u.outputs) {
    const sh = out.shape ? tup(out.shape) : "unknown";
    d += `<tr><td class="fn">OUT</td><td><div><b>${esc(out.name)}</b></div><div style="color:var(--muted)">${esc(out.dtype)} ${esc(sh)}</div></td></tr>`;
  }
  d += `</table>`;

  const ptIdx = u.ptUnit;
  if (ptIdx !== null && ptIdx !== undefined && OPS[i].units[ptIdx]) {
    const pu = OPS[i].units[ptIdx];
    d += `<div class="sec">対応する PyTorch 実装（${esc(pu.lhs)} = ${esc(unitLabel(pu))}）</div>`;
    d += `<div class="codeline">${hl(`${pu.lhs} = ${pu.rhs}`)}</div>`;
    const firstCode = pu.ops.find(o => o.code);
    if (firstCode && firstCode.code) {
      d += `<div class="formula">${esc(firstCode.code.file)}:${firstCode.code.line} · <code>${esc(firstCode.code.text)}</code></div>`;
    }
  }
  if (NOTES[i]) d += `<div class="note">${NOTES[i]}</div>`;
  if (isLast) {
    d += `<div class="formula">この ONNX 演算の出力が L${i} の出力 ${vname(i)} になる。</div>` + tensorsOf(i);
  } else if (ptIdx !== null && ptIdx !== undefined && OPS[i].units[ptIdx]) {
    d += unitTensors(i, ptIdx);
  }
  return d;
}
function unitDetail(i, k) {
  if (gran === "onnx") return onnxUnitDetail(i, k);
  const u = OPS[i].units[k], last = k === OPS[i].units.length - 1;
  let d = `<div class="hdr fam-${UFAM[u.kind] || "structure"}"><span class="badge">L${i} · ${esc(u.lhs)}</span><span class="spec">${esc(unitLabel(u))}</span>
    <button type="button" class="act-btn" data-up="${i}">↑ L${i} 全体に戻る</button></div>`;
  d += `<div class="codeline">${hl(`${u.lhs} = ${u.rhs}`)}</div>`;
  const srcs = [...u.ext, ...u.srcs.map(j => OPS[i].units[j].lhs)];
  d += `<div class="formula">入力 ${srcs.map(esc).join(", ") || "（定数）"} → 出力 ${shapeTxt(u.out)}${u.params ? ` · ${fmt(u.params)} params` : ""}</div>`;
  d += `<div class="sec">実際に呼ばれた PyTorch の関数（${u.ops.length} 回）</div><table class="ops">`;
  for (const o of u.ops) {
    const rep = o.repr ? (o.repr.startsWith("SiLU") ? "nn.SiLU()" : "nn." + o.repr.replace(/, eps=.*\)$/, ")")) : "";
    d += `<tr><td class="fn">${esc(o.op)}</td><td><div><b>${esc(o.path)}</b> <span style="color:var(--muted)">(${esc(o.mod)})</span></div>`;
    if (rep) d += `<div>${esc(rep)}${o.params ? ` · ${fmt(o.params)} params` : ""}</div>`;
    d += `<div style="color:var(--muted)">${o.ins.map(shapeTxt).join(" , ")} → ${shapeTxt(o.out)}</div>`;
    if (o.code) d += `<div class="src">${esc(o.code.file)}:${o.code.line}  <b>${esc(o.code.text)}</b></div>`;
    if (o.site) d += `<div class="src">← ${esc(o.site.file)}:${o.site.line}  ${esc(o.site.text)}</div>`;
    d += `</td></tr>`;
  }
  d += `</table>`;
  if (u.ops.some(o => o.op === "F.batch_norm")) d += `<div class="formula">F.batch_norm の実際の引数: (input, bn.running_mean, bn.running_var, bn.weight, bn.bias, training=False, eps=0.001)</div>`;
  if (NOTES[i]) d += `<div class="note">${NOTES[i]}</div>`;
  if (last) d += `<div class="formula">この演算の出力が L${i} の出力 ${vname(i)} になる。</div>` + tensorsOf(i);
  else d += unitTensors(i, k);
  return d;
}
function unitTensors(i, k) {
  const vs = UVALS[i] && UVALS[i][k], u = OPS[i].units[k], cd = clsData();
  let head = "";
  if (i === HEAD && CLS_UNITS[k]) {
    const lvs = activeLevels();
    head += renderClassQuickBar(D, selCls);
    head += `<div class="sec">${cd ? `クラス ch ${cd.id}「${esc(cd.name)}」の確信度（sigmoid 後）` : "全 80 クラスの最大確信度（sigmoid 後）"}</div><div class="tensors">`;
    for (const li of CLS_UNITS[k]) {
      const v = lvs[li];
      head += `<div class="tbox"><div class="t">P${li + 3}/${v.stride} · ${v.H}×${v.W} · 最大 ${fmtScore(v.maxscore)}</div>${canv(`data-level="${li}"`, 150)}</div>`;
    }
    head += `</div>`;
  }
  if (!vs) return head;
  if (!D.sample) return head + `<div class="formula">層の途中の演算の値は、サンプル画像（${esc(SAMPLE.source)}）で計算したものだけを持っている。「サンプルに戻す」を押すと表示される。読み込んだ画像では層の出力（最後の演算）だけを計算する。</div>`;
  const names = u.lhs.split(", ");
  let d = head + (cd && !(i === HEAD && CLS_UNITS[k]) ? `<div class="formula">※ 層内の途中演算の値はクラス非依存の実際の出力テンソルです。「${esc(cd.name)}」別の寄与は L${i} 全体（または最後の演算）で確認できます。</div>` : "");
  vs.forEach((v, o) => {
    const shape = Array.isArray(u.out[0]) ? u.out[o] : u.out;
    d += `<div class="sec">${esc(names[o] || u.lhs)} ${tup(shape)} · ${esc(SAMPLE.source)} で実際に計算した値</div><div class="tensors">`;
    if (v.kind === "map") {
      d += `<div class="tbox"><div class="t">全 ${shape[1]}ch の |値| 平均</div>${canv(`data-uv="${i},${k},${o},m"`, 132)}</div>`;
      v.ch.forEach((c, j) => { d += `<div class="tbox"><div class="t">ch ${c.idx}</div>${canv(`data-uv="${i},${k},${o},${j}"`, 84)}</div>`; });
    } else {
      const dw = 300, dh = Math.max(44, Math.min(170, Math.round(dw * v.rows / v.cols)));
      d += `<div class="tbox"><div class="t">${fmt(v.rows)} 行 × ${fmt(v.cols)} 列に並べた値</div>${canv(`data-uv="${i},${k},${o},m"`, dw, dh)}</div>`;
    }
    d += `<div class="tbox dfl">${histSVG(v, "値の分布（橙の線 = 0）", 168)}</div></div>`;
  });
  d += `<div class="formula">${vs[0].kind === "map" ? "ばらつき（標準偏差）が大きい順に 4 チャンネル。" : "最後の次元を横に、それより前の次元をまとめて縦に並べた。"}明るいほど値が大きい。</div>`;
  return d;
}
async function fillValues() {
  const body = $("val-body"), i = sel.layer, cd = clsData();
  const fBoxes = filteredBoxes(), fCands = filteredCands(), lvs = activeLevels(), at = activeAttn(), dfl = activeDfl();
  const drawTarget = async (g, s, lw, label, showExtras = true) => {
    if (fBoxes.length) {
      if (showExtras && TASK === "seg") await drawSegMasks(g, fBoxes, D.names, Math.round(640 * s), 0.45);
      drawBoxes(g, fBoxes, D.names, s, lw, label);
      if (showExtras && TASK === "pose") drawPoseSkeletons(g, fBoxes, D.pose, s);
    } else if (cd && dfl) drawDflAnchorBox(g, dfl, s, lw, label);
  };
  const ic = $("in-canvas");
  if (ic) {
    if (showHeat && i >= 0 && i < HEAD) overlay(ic, layerMapSrc(i), 0.72).then(g => drawTarget(g, 1, 2, false, false));
    else overlay(ic, null).then(g => drawTarget(g, 1, 4, true, true));
  }
  for (const c of body.querySelectorAll("canvas[data-mean]")) colorized(layerMapSrc(+c.dataset.mean), c);
  for (const c of body.querySelectorAll("canvas[data-raw-mean]")) colorized(D.layers[+c.dataset.rawMean].mean, c);
  for (const c of body.querySelectorAll("canvas[data-cam-ov]")) overlay(c, layerMapSrc(+c.dataset.camOv), 0.72, 320).then(g => drawTarget(g, 0.5, 1.8, false));
  for (const c of body.querySelectorAll("canvas[data-ch]")) {
    const [l, k] = c.dataset.ch.split(",").map(Number);
    const list = cd ? cd.layers[l].ch : D.layers[l].ch, src = list[k] && chImg(l, list[k]);
    if (src) colorized(src, c);
  }
  for (const c of body.querySelectorAll("canvas[data-uv]")) {
    const [l, k, o, w] = c.dataset.uv.split(","), v = UVALS[l][k][+o];
    colorized(w === "m" ? (v.kind === "map" ? v.mean_img : v.img) : v.ch[+w].img, c);
  }
  for (const c of body.querySelectorAll("canvas[data-level]")) overlay(c, lvs[+c.dataset.level].heat, 0.72, 320);
  if (at) {
    const atMaps = attnMapsOf(at);
    for (const c of body.querySelectorAll("canvas[data-attn]")) overlay(c, atMaps[+c.dataset.attn], 0.75, 320).then(g => {
      const s = 320 / at.W; g.strokeStyle = "#fff"; g.lineWidth = 2.5; g.strokeRect(at.qx * s, at.qy * s, s, s);
    });
  }
  const fc = $("fig-cand"); if (fc) overlay(fc, null, 0, 320).then(g => { g.globalAlpha = 0.6; drawBoxes(g, fCands, D.names, 0.5, 1.5, false); g.globalAlpha = 1; });
  const ff = $("fig-final"); if (ff) overlay(ff, null, 0, 320).then(g => drawTarget(g, 0.5, 2, true, true));
  const fd = $("fig-dfl"); if (fd && dfl) drawDflFigure(fd, D.image, dfl);
  if (D.depth) {
    for (const c of body.querySelectorAll("canvas[data-depth-inv]")) colorized(D.depth.invMap, c);
    for (const c of body.querySelectorAll("canvas[data-depth-raw]")) colorized(D.depth.map, c);
    for (const c of body.querySelectorAll("canvas[data-depth-ov]")) overlay(c, D.depth.invMap, 0.65, 320);
  }
  if (D.sem) {
    for (const c of body.querySelectorAll("canvas[data-sem-mask]")) {
      loadImg(D.sem.maskImg).then(im => { c.width = c.height = 180; const g = c.getContext("2d"); g.imageSmoothingEnabled = false; g.drawImage(im, 0, 0, 180, 180); });
    }
    for (const c of body.querySelectorAll("canvas[data-sem-ov]")) {
      Promise.all([loadImg(D.image), loadImg(D.sem.maskImg)]).then(([im, mk]) => {
        c.width = c.height = 320; const g = c.getContext("2d");
        g.drawImage(im, 0, 0, 320, 320); g.globalAlpha = 0.52; g.imageSmoothingEnabled = false; g.drawImage(mk, 0, 0, 320, 320); g.globalAlpha = 1;
      });
    }
    if (cd && cd.probImg) for (const c of body.querySelectorAll("canvas[data-sem-prob]")) colorized(cd.probImg, c);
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
    if (b) overlay(fpo, null, 0, 320).then(g => { drawBoxes(g, [b], D.names, 0.5, 2, false); drawPoseSkeletons(g, [b], D.pose, 0.5); });
  }
  for (const c of body.querySelectorAll("canvas[data-rgb]")) {
    const k = +c.dataset.rgb, im = await loadImg(D.image); c.width = c.height = 160;
    const g = c.getContext("2d"); g.drawImage(im, 0, 0, 160, 160);
    const px = g.getImageData(0, 0, 160, 160);
    for (let p = 0; p < px.data.length; p += 4) { const v = px.data[p + k]; px.data[p] = LUT[v * 3]; px.data[p + 1] = LUT[v * 3 + 1]; px.data[p + 2] = LUT[v * 3 + 2]; }
    g.putImageData(px, 0, 0);
  }
}
function renderAll(body) {
  const cd = clsData(), fBoxes = filteredBoxes(), dfl = activeDfl();
  const hdr = cd ? `各層の「${esc(cd.name)}」に対する寄与（${cd.method === "hirescam" ? "HiResCAM" : "空間相関"}）。クリックでその層を選ぶ。` : `各層の出力（全チャンネルの |値| 平均）。クリックでその層を選ぶ。`;
  let s = `<div class="formula" style="margin-bottom:8px">${hdr}</div><div class="all">`;
  s += `<div class="card fam-structure${sel.layer === -1 ? " active" : ""}" data-l="-1"><div class="h"><b>x</b>入力</div><canvas data-final="0"></canvas><div class="s">3×${IMGSZ}×${IMGSZ}</div></div>`;
  for (let i = 0; i < N; i++) {
    const [, C, H, W] = outShape(i);
    s += `<div class="card fam-${famOf(i)}${sel.layer === i ? " active" : ""}" data-l="${i}"><div class="h"><b>L${i}</b>${esc(NAME[i])}</div>`;
    if (i < HEAD) s += `<canvas data-mean="${i}"></canvas><div class="s">${cd && !cd.layers[i].active ? "寄与なし · " : ""}${C}×${H}×${W}</div>`;
    else if (TASK === "depth" && D.depth) s += `<canvas data-depth-inv="1"></canvas><div class="s">${tup(D.out_shape)} · ${D.depth.min}–${D.depth.max}m</div>`;
    else if (TASK === "sem" && D.sem) s += `<canvas data-sem-mask="1"></canvas><div class="s">${tup(D.out_shape)} · ${D.sem.nc}ch</div>`;
    else if (TASK === "classify" && D.cls) s += `<canvas data-final="0"></canvas><div class="s">${esc(D.cls.top[0].name)} (${(D.cls.top[0].prob * 100).toFixed(0)}%)</div>`;
    else s += `<canvas data-final="1"></canvas><div class="s">${tup(D.out_shape)} → ${cd && !fBoxes.length ? `最大 ${fmtScore(cd.maxscore)}` : `${fBoxes.length} 個`}</div>`;
    s += `</div>`;
  }
  body.innerHTML = s + "</div>";
  for (const c of body.querySelectorAll("canvas[data-mean]")) colorized(layerMapSrc(+c.dataset.mean), c);
  if (D.depth) for (const c of body.querySelectorAll("canvas[data-depth-inv]")) colorized(D.depth.invMap, c);
  if (D.sem) for (const c of body.querySelectorAll("canvas[data-sem-mask]")) loadImg(D.sem.maskImg).then(im => { c.width = c.height = 160; const g = c.getContext("2d"); g.imageSmoothingEnabled = false; g.drawImage(im, 0, 0, 160, 160); });
  for (const c of body.querySelectorAll("canvas[data-final]")) overlay(c, null, 0, 320).then(async g => {
    if (c.dataset.final === "1") {
      if (fBoxes.length) {
        if (TASK === "seg") await drawSegMasks(g, fBoxes, D.names, 320, 0.45);
        drawBoxes(g, fBoxes, D.names, 0.5, 2, false);
        if (TASK === "pose") drawPoseSkeletons(g, fBoxes, D.pose, 0.5);
      } else if (cd && dfl) drawDflAnchorBox(g, dfl, 0.5, 2, false);
    }
  });
}

/* ================= 選択・展開・イベント ================= */
function strip() {
  const i = sel.layer, el = $("calc-strip");
  if (sel.unit !== null) {
    const u = unitsOf(i)[sel.unit];
    if (u && u.onnxOp) {
      el.innerHTML = `L${i} · ${esc(u.onnxOp)} (${esc(u.onnxName)}) <span class="m">· ${esc(u.lhs)} = ${esc(u.rhs)} · ${shapeTxt(u.out)}</span>`;
    } else if (u) {
      el.innerHTML = `L${i} · ${esc(u.lhs)} = ${esc(u.rhs)} <span class="m">· ${u.ops.map(o => o.op).join(" → ")} · ${shapeTxt(u.out)}</span>`;
    }
  } else if (i < 0) el.innerHTML = `x · 入力 (1,3,${IMGSZ},${IMGSZ}) <span class="m">· ${esc(D.source)} を letterbox</span>`;
  else el.innerHTML = `L${i} · ${vname(i)} = self.model[${i}](${inputsOf(i).map(vname).join(", ")}) <span class="m">· ${esc(spec(i))} · → ${tup(outShape(i))} · ${fmt(paramsOf(i))} params · ${gran === "onnx" ? `ONNX 演算 ${ONNX_OPS[i].units.length} 個` : `PyTorch の演算 ${OPS[i].units.reduce((a, u) => a + u.ops.length, 0)} 回`}</span>`;
}
function renderAllPanes() { renderDiagram(); renderCode(); renderValues(); strip(); }
function select(layer, unit = null, scrollDiagram = false) {
  sel = { layer, unit };
  markDiagram(); renderCode(); renderValues(); strip();
  if (scrollDiagram) scrollToNode(layer, unit);
}
function toggle(i, open) {
  if (i < 0) return;
  const want = open ?? !expanded.has(i);
  if (want) expanded.add(i); else expanded.delete(i);
  sel = { layer: i, unit: null };
  renderAllPanes();
  scrollToNode(i, null);
}
function scrollToNode(i, u) {
  const el = $("canvas"), svg = el.querySelector("svg"); if (!svg || !geo || !geo.box[i]) return;
  const b = geo.box[i];
  let x = b.x, y = b.y, w = b.w, h = b.h;
  if (u !== null && expanded.has(i)) { const p = subLayout(i).pos.u[u]; x += p.x; y += p.y; w = p.w; h = p.h; }
  x *= zoom; y *= zoom; w *= zoom; h *= zoom;
  const left = svg.offsetLeft + x, top = svg.offsetTop + y, opt = { behavior: "smooth" };
  if (left < el.scrollLeft || left + Math.min(w, el.clientWidth - 40) > el.scrollLeft + el.clientWidth) opt.left = Math.max(0, left - 30);
  if (top < el.scrollTop || top + Math.min(h, el.clientHeight - 80) > el.scrollTop + el.clientHeight) opt.top = Math.max(0, top - 50);
  if ("left" in opt || "top" in opt) el.scrollTo(opt);
}
function badge() {
  const cd = clsData();
  if (cd) {
    $("det-badge").textContent = TASK === "sem"
      ? `表示: ${cd.id}:${cd.name} (${cd.pct}%)`
      : TASK === "classify"
        ? `表示: #${cd.id} ${cd.name} (${(cd.maxscore * 100).toFixed(1)}%)`
        : `表示: ch${cd.id} ${cd.name}` + (cd.count ? ` ×${cd.count}` : ` (${fmtScore(cd.maxscore)})`);
    return;
  }
  if (TASK === "classify" && D.cls) {
    const t0 = D.cls.top[0];
    $("det-badge").textContent = `予測: ${t0.name} (${(t0.prob * 100).toFixed(1)}%)`;
    return;
  }
  if (TASK === "depth" && D.depth) {
    $("det-badge").textContent = `深度: ${D.depth.min}–${D.depth.max}m (平均 ${D.depth.mean}m)`;
    return;
  }
  if (TASK === "sem" && D.sem) {
    $("det-badge").textContent = "領域: " + D.sem.shares.slice(0, 3).map(s => `${s.name} ${Math.round(s.pct)}%`).join(" · ");
    return;
  }
  const c = {}; for (const b of D.boxes) c[b.name] = (c[b.name] || 0) + 1;
  $("det-badge").textContent = "検出: " + (D.boxes.length ? Object.entries(c).map(([k, v]) => v > 1 ? `${k}×${v}` : k).join(" · ") : "なし");
}
function setClass(val) {
  const next = val === "" || val === null || val === undefined ? null : +val;
  if (next !== null && (!D.classes || !D.classes[String(next)])) {
    if (!D.sample && lastOnnx) D.classes[String(next)] = buildOnnxClass(lastOnnx, next, D.boxes);
    else return;
  }
  selCls = next;
  selInst = 0;
  clsPicker.syncControls(); badge();
  renderDiagram(); renderValues(); strip();
}
function applyData(nd) {
  D = nd; if (D.sample) lastOnnx = null;
  selCls = null;
  for (const k in svgThumb) delete svgThumb[k];
  $("sample").hidden = D.sample;
  clsPicker.populate(); badge();
  renderDiagram(); renderValues(); strip();
}

const clsPicker = createClassPicker({ getData: () => D, getSelected: () => selCls, getClassInfo: classInfoOf, onSelect: setClass });

$("canvas").addEventListener("click", e => {
  const ti = e.target.closest("[data-toggle-img]"); if (ti) { toggleLayerImg(+ti.dataset.toggleImg); return; }
  const ex = e.target.closest("[data-exp]"); if (ex) { toggle(+ex.dataset.exp); return; }
  const n = e.target.closest(".node"); if (n) select(+n.dataset.l, n.dataset.u !== undefined ? +n.dataset.u : null);
});
$("canvas").addEventListener("dblclick", e => {
  if (e.target.closest("[data-exp], [data-toggle-img]") || e.target.closest(".node.unit, .node.io")) return;
  const n = e.target.closest(".node, .outer"); if (n) toggle(+n.dataset.l);
});
$("layer-vis-btn").onclick = () => toggleLayerDrawer();
$("layer-drawer-close").onclick = () => toggleLayerDrawer(false);
$("layer-drawer").addEventListener("click", e => {
  const pr = e.target.closest("[data-lpreset]"); if (pr) { applyLayerPreset(pr.dataset.lpreset); return; }
  const lv = e.target.closest("[data-lvis]"); if (lv) { toggleLayerImg(+lv.dataset.lvis); return; }
  const lg = e.target.closest("[data-lgrp]");
  if (lg) {
    const ids = LAYER_GROUPS[+lg.dataset.lgrp].ids, allOff = ids.every(i => hiddenImgs.has(i));
    for (const i of ids) { if (allOff) hiddenImgs.delete(i); else hiddenImgs.add(i); }
    renderLayerDrawer(); renderDiagram();
  }
});
$("code-pre").addEventListener("click", e => {
  const ex = e.target.closest("[data-exp]"); if (ex) { toggle(+ex.dataset.exp); return; }
  const r = e.target.closest("div[data-l]"); if (r) select(+r.dataset.l, r.dataset.u !== undefined ? +r.dataset.u : null, true);
});
$("code-pre").addEventListener("dblclick", e => { const r = e.target.closest("div[data-l]"); if (r && !r.classList.contains("sub") && +r.dataset.l >= 0) { getSelection()?.removeAllRanges(); toggle(+r.dataset.l); } });
$("val-body").addEventListener("click", e => {
  const ex = e.target.closest("[data-exp]"); if (ex) { toggle(+ex.dataset.exp); return; }
  const up = e.target.closest("[data-up]"); if (up) { select(+up.dataset.up, null, true); return; }
  const h = e.target.closest("[data-heat]"); if (h) { showHeat = h.dataset.heat === "1"; renderValues(); return; }
  const op = e.target.closest("[data-open-picker]"); if (op) { clsPicker.toggle(true); return; }
  const sc = e.target.closest("[data-set-cls]"); if (sc) { setClass(sc.dataset.setCls); return; }
  const pk = e.target.closest("[data-pick-cls]"); if (pk) { const cid = +pk.dataset.pickCls; setClass(selCls === cid ? null : cid); return; }
  const ins = e.target.closest("[data-inst]"); if (ins) { selInst = +ins.dataset.inst; renderValues(); return; }
  const tp = e.target.closest("[data-toggle-protos]"); if (tp) { showAllProtos = !showAllProtos; renderValues(); return; }
  const c = e.target.closest(".card[data-l]"); if (c) { mode = "sel"; select(+c.dataset.l, null, true); }
});
$("mode-sel").onclick = () => { mode = "sel"; renderValues(); };
$("mode-all").onclick = () => { mode = "all"; renderValues(); };
function setGran(next) {
  if (gran === next) return;
  const prevUnit = sel.unit, prevLayer = sel.layer;
  gran = next;
  $("gran-onnx").classList.toggle("active", gran === "onnx");
  $("gran-pt").classList.toggle("active", gran === "pytorch");
  if (prevUnit !== null && prevLayer >= 0) {
    if (gran === "pytorch") {
      const ou = ONNX_OPS[prevLayer] && ONNX_OPS[prevLayer].units[prevUnit];
      sel.unit = (ou && ou.ptUnit !== null && ou.ptUnit !== undefined && OPS[prevLayer].units[ou.ptUnit]) ? ou.ptUnit : null;
    } else {
      const idx = ONNX_OPS[prevLayer] ? ONNX_OPS[prevLayer].units.findIndex(u => u.ptUnit === prevUnit) : -1;
      sel.unit = idx >= 0 ? idx : null;
    }
  }
  renderAllPanes();
}
$("gran-onnx").onclick = () => setGran("onnx");
$("gran-pt").onclick = () => setGran("pytorch");
$("expand-all").onclick = () => { for (let i = 0; i < N; i++) expanded.add(i); renderAllPanes(); };
$("collapse-all").onclick = () => { expanded.clear(); sel.unit = null; renderAllPanes(); };
$("thumb-size").addEventListener("input", e => { thumbSize = +e.target.value; $("thumb-val").textContent = thumbSize + "px"; renderDiagram(); });
addEventListener("keydown", e => {
  if (e.target.closest("input,textarea,button,select")) return;
  const i = sel.layer;
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    const d = e.key === "ArrowDown" ? 1 : -1;
    if (i >= 0 && expanded.has(i)) {
      const n = unitsOf(i).length, u = sel.unit === null ? (d > 0 ? 0 : -1) : sel.unit + d;
      if (u >= 0 && u < n) { select(i, u, true); return; }
      if (sel.unit !== null && u < 0) { select(i, null, true); return; }
    }
    select(Math.max(-1, Math.min(N - 1, i + d)), null, true);
  }
  if (e.key === "Enter") toggle(i);
});

bindDivider($("divider"), "pane-left", "pane-right");
bindDivider($("h-divider"), "pane-code", "pane-values");
$("title-pill").textContent = `${META.title} 計算モデル`;
$("model-nav").innerHTML = MODEL_LINKS.map(m => `<a href="${m.file}" class="${m.id === META.id ? "active" : ""}" title="${m.title} の可視化を開く">${m.label}</a>`).join("");
const topHp = HEAD_PAGES[META.id];
if (topHp) { const hlEl = $("head-link"); hlEl.href = topHp[0]; hlEl.textContent = topHp[1]; hlEl.title = `${META.title} の Head 各中間層・PyTorch 関数可視化を開く`; hlEl.hidden = false; }
$("gran-onnx").textContent = `ONNX (${ONNX_TOTAL})`;
$("gran-pt").textContent = `PyTorch (${PT_TOTAL})`;
$("expand-all").title = `全 ${N} 層を現在の粒度で展開`;
$("spec-pill").textContent = `${N} 層 (L0–L${HEAD}) · ONNX ${ONNX_TOTAL} ops · ${fmt(D.total_params)} params · ダブルクリックで展開`;
if (TASK === "depth" || !D.classOrder || !D.classOrder.length) {
  $("cls-bar").hidden = true;
} else {
  const clLbl = $("cls-bar").querySelector(".lbl"), cpBtn = $("cls-picker-btn");
  if (TASK === "classify") { clLbl.textContent = `Top-${D.classOrder.length} クラス:`; cpBtn.textContent = "一覧"; }
  else if (TASK === "sem") { clLbl.textContent = `クラス (${NC}ch):`; cpBtn.textContent = `${NC}ch 一覧`; }
  else if (TASK === "rtdetr") { clLbl.textContent = `クラス (Top-${D.classOrder.length}):`; cpBtn.textContent = "一覧"; }
  clsPicker.populate();
}
badge();
renderAllPanes();
