/* ================= データ定数・モデルメタ・UI 状態・共通アクセサ ================= */
const SAMPLE = /*__DATA__*/;
const OPS = /*__OPS__*/;
const UVALS = /*__UNITVALS__*/; // 層の途中の各演算の実際の出力（バスの写真）
const ONNX_OPS = /*__ONNX_OPS__*/;
const MODEL_LINKS = /*__MODEL_LINKS__*/;
const HEAD_PAGES = /*__HEAD_PAGES__*/;

let D = SAMPLE;

const shapeTxt = s => !s ? "unknown" : (Array.isArray(s[0]) ? s.map(tup).join(" ") : tup(s));
const overlay = (canvas, heatSrc, alpha = 0.6, size = 640) => overlayImg(canvas, D.image, heatSrc, alpha, size);

/* ---------- モデル構造メタ ---------- */
const META = SAMPLE.meta;
const N = META.n;
const HEAD = META.headIdx;
const TASK = META.task || "detect";
const NC = META.nc || Object.keys(SAMPLE.names).length;
const IMGSZ = META.imgsz || 640;
const IN_CH = META.inCh || 3;
const ONNX_FILE = (META.weights || "model.pt").replace(/\.pt$/, ".onnx");
const ONNX_TOTAL = Object.values(ONNX_OPS).reduce((s, l) => s + l.units.length, 0);
const PT_TOTAL = Object.values(OPS).reduce((s, l) => s + l.units.length, 0);

const spec = i => OPS[i].spec;
const typ = i => OPS[i].type;
const inputsOf = i => { const f = OPS[i].f; return (Array.isArray(f) ? f : [f]).map(j => j < 0 ? i + j : j); };
const usersOf = i => [...Array(N).keys()].filter(j => inputsOf(j).includes(i));
const vname = j => j < 0 ? "x" : "x" + j;
const outShape = i => i < 0 ? [1, IN_CH, IMGSZ, IMGSZ] : i < HEAD ? [1, D.layers[i].C, D.layers[i].H, D.layers[i].W] : D.out_shape;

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
  Conv: "conv", DWConv: "conv", SCDown: "conv", AConv: "conv", ADown: "conv", HGStem: "conv",
  C3: "ff", C3k2: "ff", C2f: "ff", C2fCIB: "ff", ELAN1: "ff", RepNCSPELAN4: "ff", HGBlock: "ff", RepC3: "ff",
  SPPF: "router", SPPELAN: "router", MaxPool2d: "router",
  C2PSA: "attention", PSA: "attention", A2C2f: "attention", AIFI: "attention",
  Upsample: "structure", Concat: "structure", ZeroPad2d: "structure",
  Detect: "output", v10Detect: "output", Segment: "output", Segment26: "output", Pose: "output", Pose26: "output",
  OBB: "output", OBB26: "output", YOLOESegment: "output", YOLOESegment26: "output",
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

const LAYER_GROUPS = COLS.slice(0, -1).map((title, c) => ({
  name: title.replace(/\s*\(.*\)$/, "").replace(/^NECK · /, "").replace(/^BACKBONE.*/, "Backbone").replace(/^ENCODER.*/, "Encoder"),
  ids: [...Array(HEAD).keys()].filter(i => COL(i) === c),
})).filter(g => g.ids.length);

/* ---------- 各層の補足ノート・説明文 ---------- */
const NOTES = {};
for (let i = 0; i < HEAD; i++) {
  if (typ(i) === "SPPF" && OPS[i].units.filter(u => u.kind === "max_pool2d").length > 3) {
    NOTES[i] = "<code>max_pool2d</code> が 6 回あるのは、ultralytics が CPU では 5×5 の最大値プーリングを 1×5 と 5×1 の 2 回に分けて計算するため（結果は 5×5 と同じ）。GPU では 3 回。";
  }
}
if (ATTN_LAYER !== null) {
  NOTES[ATTN_LAYER] = typ(ATTN_LAYER) === "A2C2f"
    ? "YOLO12 の Area Attention（<code>AAttn</code>）は、<code>nn.MultiheadAttention</code> を使わず <code>flatten</code>・<code>permute</code>・<code>split</code>・<code>@</code>・<code>softmax</code> と 7×7 depthwise 位置符号化（<code>pe</code>）で直接計算している。"
    : typ(ATTN_LAYER) === "AIFI"
      ? "RT-DETR の <code>AIFI</code>（Attention-based Intra-scale Feature Interaction）は、最高解像度ではなく最深 P5（20×20 = 400 トークン）にだけ 2D sin-cos 位置符号化付き 8-head Transformer Encoder を適用して計算量を抑えている。"
      : "注意の部分は <code>nn.MultiheadAttention</code> を使わず、<code>view</code>・<code>split</code>・<code>transpose</code>・<code>@</code>・<code>softmax</code> を直接呼んでいる。";
}
const HEAD_NOTES = {
  seg: "<code>Segment</code> は通常の Detect（箱 + 80 クラス）に加え、P3 特徴から <code>Proto</code>（ConvTranspose2d 含む）で 32 枚のベースマスク <code>(1,32,160,160)</code> を生成し、各アンカーで 32 個の係数（<code>cv4</code>）を予測する。検出ごとに <code>sigmoid(Σ c_k · P_k)</code> を計算して箱で切り抜くとインスタンスマスクになる。",
  pose: "<code>Pose</code> は person（1 クラス）の箱予測に加え、<code>cv4</code> 枝で COCO 17 関節 × 3（x, y, 可視確信度）= 51ch を各アンカーで予測する。推論時はアンカー座標と stride を使って画像座標へデコードし、確信度には <code>sigmoid</code> を掛ける。",
  obb: "<code>OBB</code>（Oriented Bounding Box）は通常の箱・クラス枝に加え、<code>cv4</code> 枝で回転角 <code>θ = (sigmoid(a) - 0.25) × π</code>（-45°〜+135°）を各アンカーで予測し、斜め向きの物体を回転矩形 <code>(cx, cy, w, h, θ)</code> で検出する。",
  classify: "<code>Classify</code> Head は 1×1 Conv で 1280ch に広げた後、<code>AdaptiveAvgPool2d(1)</code>（ONNX では <code>GlobalAveragePool</code>）で空間次元を 1×1 に集約し、全結合層（<code>Linear</code> / <code>Gemm</code>）で ImageNet 1000 クラスの確率を出力する。",
  depth: "<code>Depth</code> Head は 3 スケール（80×80・40×40・20×20）の特徴を 1×1 Conv で 256ch に揃え、アップサンプル＋加算と 3×3 Conv で段階的に融合してから <code>ConvTranspose2d</code> で 160×160 に拡大し、最後に <code>Clip → Exp</code> で正の深度値を出力する。",
  sem: "<code>SemanticSegment</code> は FPN の P3 出力（80×80）に 3×3 Conv + 1×1 Conv を適用して Cityscapes 19 クラスのピクセルごとのスコアマップ <code>(1, 19, 80, 80)</code> を予測する（ONNX エクスポート時は入力サイズへ拡大後 <code>ArgMax</code>）。",
  rtdetr: "<code>RTDETRDecoder</code> は 3 スケールの特徴から上位 300 個のオブジェクトクエリを初期選択し、6 層の <b>Multi-Scale Deformable Attention</b>（ONNX では <code>GridSample</code>）で反復的に位置とクラスを洗練する。1 対 1 マッチング学習により <b>NMS 不要</b>で直接 300 個の予測 <code>(1, 300, 6)</code> を出力する。",
};
NOTES[HEAD] = HEAD_NOTES[TASK] || (REG_MAX === 1
  ? `${META.title} の Detect は DFL（16 段階の分布予測）を廃止し、箱の 4 辺の距離を 4ch で直接予測する（<code>reg_max=1</code>）。推論時の後処理で <code>anchors</code> から xywh に変換し <code>strides</code> 倍する。`
  : (typ(HEAD) === "v10Detect"
    ? "後半の <code>view → transpose → softmax → conv2d（重み固定の DFL）</code> から最後の <code>cat</code> までは推論時の後処理。<code>v10Detect</code> は学習時の one2many 枝と NMS-free 用の one2one 枝の両方を内蔵している。"
    : "後半の <code>view → transpose → softmax → conv2d（重み固定の DFL）</code> から最後の <code>cat</code> までは推論時だけ走る後処理。箱の 16 段階の分布を距離に直し、<code>anchors</code>（マスの中心）から xywh に変換して <code>strides</code> 倍する。"));

function descOf(i) {
  if (i < 0) return IN_CH === 1
    ? `元の画像を長辺 ${IMGSZ} に縮小し letterbox 後、1 チャンネルのグレースケール（0〜1）に変換したものが <code>x</code>。`
    : `元の画像を長辺 ${IMGSZ} に縮小し、余白を灰色（114）で埋めて ${IMGSZ}×${IMGSZ} にする（letterbox）。画素値を 0〜1 にして RGB の 3 チャンネルに並べたものが <code>x</code>。`;
  const t = typ(i), [, C, H] = outShape(i);
  const byType = {
    Conv: () => COL(i) === 0
      ? `畳み込みで特徴を抽出し（${H}×${H}, ${C}ch）、SiLU を通す。学習時の BatchNorm は推論用に Conv の重みへ融合済み。`
      : `特徴マップのチャンネル変換またはストライド 2 のダウンサンプリング（${H}×${H}, ${C}ch）を行う。`,
    DWConv: () => `Depthwise 畳み込み（グループ数 = チャンネル数）で空間解像度を半分（${H}×${H}）にしながら軽量にダウンサンプリングする。`,
    HGStem: () => `RT-DETR（HGNetv2）の入力 Stem。複数の 3×3 / 2×2 畳み込みと MaxPool を組み合わせて 1/4 解像度（${H}×${H}, ${C}ch）の初期特徴を作る。`,
    HGBlock: () => `HGNetv2 の基本ブロック。複数段の 3×3 / 5×5 Conv の出力をすべて <code>cat</code> し、1×1 Squeeze + Excitation Conv で ${C}ch に統合する。`,
    AIFI: () => `RT-DETR の Transformer Encoder 層。P5（${H}×${H} = ${H * H} マス）に 2D sin-cos 位置符号化を加えて 8-head 自己注意 + FFN で画像全体の大域文脈を統合する。`,
    RepC3: () => `RT-DETR Hybrid Encoder（CCFM）の特徴融合ブロック。1×1 Conv で 2 分岐し、片方を RepVgg ブロック列に通してから加算して ${C}ch にまとめる。`,
    Classify: () => `ImageNet ${NC} クラス分類ヘッド。1×1 Conv で 1280ch に拡張 → Global Average Pooling → 全結合層で 1000 クラスの確率を予測する。`,
    Depth: () => `YOLO26 の単眼深度推定ヘッド。3 スケールの特徴を融合し、<code>ConvTranspose2d</code> で 160×160 にアップサンプルして各ピクセルの深度マップを直接予測する。`,
    SemanticSegment: () => `YOLO26 のセマンティックセグメンテーションヘッド。P3（80×80）特徴から Cityscapes ${NC} クラスのピクセル単位クラスマップを予測する。`,
    RTDETRDecoder: () => `RT-DETR の 6 層 Deformable Transformer Decoder。300 個のオブジェクトクエリが P3/P4/P5 特徴からサンプリング（<code>GridSample</code>）して箱と 80 クラスを NMS なしで直接予測する。`,
    SCDown: () => `YOLOv10 の空間・チャンネル分離ダウンサンプリング。1×1 Conv でチャンネルを ${C} に調整してから、3×3・ストライド 2 の depthwise Conv で縦横を半分（${H}×${H}）にし、計算量を抑える。`,
    AConv: () => `YOLOv9 のダウンサンプリング層。2×2 の平均プーリング（<code>avg_pool2d</code>）で平滑化してから 3×3・ストライド 2 の Conv で縦横を半分（${H}×${H}）にし、情報の欠落を抑える。`,
    ADown: () => `YOLOv9c の並列ダウンサンプリング層。入力チャンネルを 2 分割し、片方は平均プーリング＋3×3 s2 Conv、もう片方は最大プーリング＋1×1 Conv で並列縮小して <code>cat</code> する。`,
    C3: () => `YOLOv5 の CSP Bottleneck ブロック（3 つの 1×1 Conv）。入力を 2 分岐し、片方を Bottleneck 列に通してから <code>cat</code> → 1×1 Conv で ${C}ch にまとめる。`,
    MaxPool2d: () => `最大値プーリング（<code>F.max_pool2d</code>）で空間解像度を縮小（${H}×${H}）し、強いエッジ特徴を残す（YOLOv3-tiny のダウンサンプリング方式）。`,
    ZeroPad2d: () => `空間端を 0 でパディング（<code>F.pad</code>）し、直後のストライド 1 の 2×2 MaxPool で解像度を保つための調整層。`,
    OBB: () => `3 つの解像度で箱（DFL 64ch）・クラス（${NC}ch）・回転角 θ（<code>cv4</code> 1ch）を予測し、斜め向きの回転バウンディングボックス <code>(cx, cy, w, h, θ)</code> を検出する。`,
    OBB26: () => `YOLO26 の回転矩形ヘッド。DFL なしの 4ch 直接距離回帰とクラス（${NC}ch）・回転角 θ（1ch）を組み合わせて回転矩形を予測する。`,
    YOLOESegment: () => `YOLOE Prompt-Free の 4,585 語彙インスタンスセグメンテーションヘッド。<code>LRPC</code>（Lazy Region-Prompt Contrastive）で事前テキストプロンプトなしに 4,585 クラスを識別し、32 ベースマスクと合成する。`,
    YOLOESegment26: () => `YOLOE-26 Prompt-Free の 4,585 語彙セグメンテーションヘッド。DFL なし 4ch 直接箱予測・<code>LRPC</code> 4,585 クラス分類・<code>Proto26</code>（3 スケール融合ベースマスク）を統合する。`,
    C2f: () => `1×1 Conv で広げてチャンネルを 2 つに分け（<code>chunk</code>）、片方を Bottleneck に順に通しながら途中の出力をすべて <code>cat</code> し、1×1 Conv で ${C} チャンネルにまとめる（YOLOv8/v10 の基本ブロック）。`,
    C2fCIB: () => `C2f の Bottleneck を CIB（Compact Inverted Block: depthwise Conv 中心の軽量ブロック）に置き換えた層（YOLOv10 の高チャンネル段で使用）。`,
    C3k2: () => `1×1 Conv で広げてチャンネルを 2 つに分け（<code>chunk</code>）、片方だけを ${NAME[i].includes("PSA") ? "C3k / PSABlock（畳み込み + 自己注意）" : spec(i).includes("c3k=True") ? "C3k（Bottleneck 2 段の小さな CSP）" : "Bottleneck（3×3 Conv 2 回 + 足し算の近道）"}に通す。分けた 2 つと処理した結果を <code>cat</code> して、1×1 Conv で ${C} チャンネルにまとめる。`,
    A2C2f: () => spec(i).includes("a2=True")
      ? `YOLO12 の Area-Attention ブロック（<code>A2C2f</code>）。1×1 Conv で絞った特徴を、領域分割自己注意（<code>AAttn</code>${spec(i).includes("area=4") ? ", 4 領域分割" : ", 全域 20×20 = 400 マス"}）+ MLP の <code>ABlock</code> に繰り返し通し、途中の出力をすべて <code>cat</code> して 1×1 Conv で ${C} チャンネルにまとめる。`
      : `YOLO12 の <code>A2C2f</code>（<code>a2=False</code>）。Neck 段では Area Attention を使わず <code>C3k</code> ブロックで特徴を統合し、1×1 Conv で ${C} チャンネルにまとめる。`,
    ELAN1: () => `YOLOv9 の ELAN ブロック。1×1 Conv でチャンネルを 2 つに分け、片方を 3×3 Conv で段階的に処理した途中の特徴をすべて <code>cat</code> して ${C} チャンネルに統合する。`,
    RepNCSPELAN4: () => `YOLOv9 の主力ブロック（CSP + ELAN + RepNConv）。1×1 Conv で 2 分割した特徴を RepNCSP（再パラメータ化可能な残差ブロック）と 3×3 Conv に順に通し、全段階を <code>cat</code> して ${C} チャンネルにまとめる。`,
    SPPF: () => `1×1 Conv で半分に絞ってから、5×5 の最大値プーリングを 3 回重ねる。プーリング前と 3 回分の 4 つを <code>cat</code> すると、5・9・13 マス四方を見たのと同じ範囲の情報が 1 つにまとまる。`,
    SPPELAN: () => `YOLOv9 の空間ピラミッドプーリング層。1×1 Conv でチャンネルを絞ったあと、5×5 最大値プーリングを 3 回重ねた結果をすべて <code>cat</code> し、1×1 Conv で ${C} チャンネルにまとめる。`,
    C2PSA: () => `半分のチャンネルだけを PSA（マルチヘッド自己注意 + FFN）に通す。20×20 = 400 マスのそれぞれが、他の 400 マスすべてとの関連度（400×400）を計算して画像全体の文脈を集める。`,
    PSA: () => `YOLOv10 の Partial Self-Attention。チャンネルを半分に分け、片方だけをマルチヘッド自己注意 + FFN に通して 20×20 = 400 マス全体の大域的な文脈を取り込み、もう片方と <code>cat</code> して戻す。`,
    Upsample: () => `最近傍補間（<code>F.interpolate</code>, nearest）で縦横を 2 倍（${H}×${H}）にする。学習するパラメータはない。`,
    Concat: () => `<code>torch.cat(dim=1)</code> でチャンネル方向に並べる（${inputsOf(i).map(j => `${vname(j)} ${outShape(j)[1]}ch`).join(" + ")} = ${C}ch）。深い層の「何があるか」と浅い層の「どこにあるか」を合わせる。`,
    Segment26: () => `YOLO26 の Segment26 Head。3 スケールで箱（DFL なし 4ch 直接距離）・クラス（80ch）・マスク係数（32ch）を予測し、さらに <code>Proto26</code> が P3+P4+P5 の 3 スケールを融合してから 32 枚のベースマスク <code>(1, 32, 160, 160)</code> を生成する。`,
    Pose26: () => `YOLO26 の Pose26 Head。箱（DFL なし 4ch 直接距離）・クラス（1ch: person）・17 キーポイント（51ch, 85ch 共有特徴 + RLE 学習）を予測する（<code>(1, 56, 8400)</code>）。`,
    Segment: () => `3 つの解像度（80×80・40×40・20×20）で箱（64ch）・クラス（80ch）・マスク係数（32ch）を予測し（<code>(1, 116, 8400)</code>）、並行して P3 から 32 枚のベースマスク <code>(1, 32, 160, 160)</code> を生成する。NMS 後の各検出で係数とベースマスクを合成してインスタンスマスクを作る。`,
    Pose: () => `3 つの解像度（80×80・40×40・20×20）で人物の箱（64ch）・クラス（1ch: person）・17 キーポイント（17×3 = 51ch）を予測する。全部で 8400 マス → <code>(1, 56, 8400)</code>。最後に NMS で重複を除いて人物ごとの骨格を得る。`,
    Detect: () => REG_MAX === 1
      ? `3 つの解像度（80×80・40×40・20×20）の各マスで、箱（4 辺の距離を直接予測 = 4ch, DFL なし）とクラス（80ch）を別々の枝で予測する。全部で 6400 + 1600 + 400 = 8400 マス → <code>(1, 84, 8400)</code>。`
      : `3 つの解像度（80×80・40×40・20×20）の各マスで、箱（4 辺 × ${REG_MAX} 段階の分布 = ${4 * REG_MAX}ch）とクラス（80ch）を別々の枝で予測する。全部で 6400 + 1600 + 400 = 8400 マス → <code>(1, 84, 8400)</code>。最後に NMS（確信度 0.25 以上、IoU 0.7）で重なりを除く。`,
  };
  byType.v10Detect = byType.Detect;
  return byType[t] ? byType[t]() : "";
}

/* ---------- ユニット表示名・分類ユニット索引 ---------- */
const UFAM = OP_FAM;
const PT_OP_LABEL = {
  add: "+ add", sub: "− sub", mul: "× mul", div: "÷ div",
  silu: "SiLU", relu: "ReLU", gelu: "GELU", linear: "Linear",
  layer_norm: "LayerNorm", matmul: "@ matmul", multi_head_attention_forward: "MultiheadAttn",
  interpolate: "interpolate", getitem: "slice", setitem: "slice=",
  float: "to float32", grid_sampler: "grid_sample",
};

let gran = "onnx"; // "onnx" (ONNX 原始演算粒度) | "pytorch" (PyTorch 演算粒度)
const unitsOf = i => (gran === "onnx" && ONNX_OPS[i] ? ONNX_OPS[i].units : OPS[i].units);

function unitLabel(u) {
  if (u.onnxOp) return onnxOpLabel(u, "Resize");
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
  return PT_OP_LABEL[u.kind] || u.kind;
}

const dimsShort = s => {
  if (!s || !s.length) return "scalar";
  return Array.isArray(s[0])
    ? (s.every(t => t && s[0] && t.join() === s[0].join()) ? `${s.length}× ${s[0].slice(1).join("×")}` : s.map(t => (t ? t.slice(1).join("×") : "?")).join(" | "))
    : (s.length > 1 ? s.slice(1).join("×") : String(s[0]));
};

const CLS_UNITS = {};
OPS[HEAD].units.forEach((u, k) => {
  if (u.kind === "sigmoid" && Array.isArray(u.out) && u.out[1] === NC) CLS_UNITS[k] = [0, 1, 2];
  else if (u.kind === "conv" && u.ops[0] && !u.ops[0].path.endsWith(".conv") && Array.isArray(u.out) && u.out[1] === NC) {
    const li = [80, 40, 20].indexOf(u.out[2]);
    if (li >= 0) CLS_UNITS[k] = [li];
  }
});

/* ---------- UI 状態 & アクセサ ---------- */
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
