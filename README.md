# YOLO Architecture Viz

Ultralytics YOLO（**v8 / v9 / v10 / 11 / 12 / 26** · **Detect / Seg / Pose / Classify / Depth / Semantic**）および **RT-DETR** の順伝播を、**層の図・PyTorch / ONNX コード・実際のテンソル値**の 3 画面で対応付けて確認できる静的 HTML 可視化ツールです。

- **公開ページ（GitHub Pages）**: https://nnn112358.github.io/yolo-architecture-viz/

---

## 対応モデル・ページ一覧（全 28 ページ）

各ページ上部のナビゲーションバーから、モデル・タスク間および対応する Head 詳細ページへ相互に切り替えられます。

| モデル | タスク | 全体モデル | Head 詳細（PyTorch 関数分解） | 主なアーキテクチャ特徴 |
| :--- | :--- | :--- | :--- | :--- |
| **YOLOv8n** | Detect | [yolov8_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov8_viz.html) | [yolov8n_detect_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov8n_detect_head_viz.html) | 23 層 · `C2f` · 標準 3×3 Conv `cv3` · DFL |
| **YOLOv8n-seg** | Segment | [yolov8_seg_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov8_seg_viz.html) | [yolov8n_segment_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov8n_segment_head_viz.html) | `Segment` · `Proto` 32 ベースマスク (160×160) |
| **YOLOv8n-pose** | Pose | [yolov8_pose_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov8_pose_viz.html) | [yolov8n_pose_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov8n_pose_head_viz.html) | `Pose` · COCO 17 関節骨格 (`51ch`) |
| **YOLOv8n-cls** | Classify | [yolov8_cls_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov8_cls_viz.html) | — | 10 層 · Neck なし · `GlobalAveragePool` + ImageNet 1000 クラス分類 |
| **YOLOv9t** | Detect | [yolov9_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov9_viz.html) | [yolov9t_detect_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov9t_detect_head_viz.html) | 23 層 · `ELAN1` / `AConv` / `RepNCSPELAN4` / `SPPELAN` |
| **YOLOv10n** | Detect | [yolov10_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov10_viz.html) | [yolov10n_detect_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov10n_detect_head_viz.html) | 24 層 · `SCDown` / `PSA` / `C2fCIB` / `v10Detect` |
| **YOLO11n** | Detect | [yolo11_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo11_viz.html) | [yolo11n_detect_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo11n_detect_head_viz.html) | 24 層 · `C3k2` / `C2PSA` · DWConv `cv3` · ブラウザ推論対応 |
| **YOLO11n-seg** | Segment | [yolo11_seg_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo11_seg_viz.html) | [yolo11n_segment_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo11n_segment_head_viz.html) | `Segment` · DWConv `cv3` + `Proto` 32 マスク |
| **YOLO11n-pose** | Pose | [yolo11_pose_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo11_pose_viz.html) | [yolo11n_pose_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo11n_pose_head_viz.html) | `Pose` · DWConv `cv3` + COCO 17 関節骨格 |
| **YOLO12n** | Detect | [yolo12_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo12_viz.html) | [yolo12n_detect_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo12n_detect_head_viz.html) | 22 層 · **Area Attention (`A2C2f` / `AAttn`)** · SPPF なし · DWConv `cv3` |
| **YOLO26n** | Detect | [yolo26_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26_viz.html) | [yolo26n_detect_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26n_detect_head_viz.html) | 24 層 · **DFL なし (`reg_max=1`) 直接 4 辺回帰** · `C3k2+PSA` |
| **YOLO26n-seg** | Segment | [yolo26_seg_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26_seg_viz.html) | [yolo26n_segment_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26n_segment_head_viz.html) | `Segment26` · **`Proto26` 3 スケール融合** + DFL なし |
| **YOLO26n-pose** | Pose | [yolo26_pose_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26_pose_viz.html) | [yolo26n_pose_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26n_pose_head_viz.html) | `Pose26` · 85ch 共有 `cv4` → `cv4_kpts` + 直接オフセット |
| **YOLO26n-depth** | Depth | [yolo26_depth_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26_depth_viz.html) | — | 24 層 · 単眼深度推定 (`Depth` Head · 3 スケール融合 + `ConvTranspose`) |
| **YOLO26n-sem** | Semantic | [yolo26_sem_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26_sem_viz.html) | — | 18 層 · PAN なし · `SemanticSegment` (Cityscapes 19 クラス) |
| **RT-DETR-L** | DETR | [rtdetr_l_viz.html](https://nnn112358.github.io/yolo-architecture-viz/rtdetr_l_viz.html) | — | 29 層 · `HGNetv2` + 8-head `AIFI` + 6 層 `RTDETRDecoder` (300 クエリ · NMS 不要) |

---

## 主な機能

### 1. モデル全体ページ（`*_viz.html`）
- **3 ペイン連動表示**
  - **左（層の図）**: Backbone / FPN / PAN / Head の 4 列レイアウトで各層とスキップ接続（点線）を図示。サムネイルのサイズ変更スライダー（24px〜150px）と、層を残したまま画像のみ ON/OFF できる「画像表示」パネルを装備。
  - **右上（PyTorch / ONNX コード）**: `x2 = self.model[2](x1)` 形式で順伝播を書き下し。ダブルクリックまたは行末の `⊞` で層を展開でき、上部トグルから **ONNX 原始演算**（`*.onnx` と完全同一のノード・属性・重み統計）と **PyTorch 演算**を切り替え可能。すべて展開 / すべて折りたたみにも対応。
  - **右下（実際の値）**: 各層の出力特徴マップ（上位 8 チャンネル）、自己注意（C2PSA / PSA）の注意重み、Head 出力（確信度マップ・DFL / 直接回帰・NMS・インスタンスマスク・17 関節骨格）を表示。
- **全 80 クラス（`80ch`）選択・HiResCAM 連動**: プルダウンまたは検索・並び替え付きの「80ch 一覧」から任意のクラスを選ぶと、中間層の HiResCAM 寄与マップ・上位チャンネル・自己注意・Head 出力が選択クラスのみに切り替わります。
- **キーボード操作**: `↑` / `↓` で層（展開中は内部演算）を移動、`Enter` で展開・折りたたみ。

### 2. Head 専用ページ（`*_head_viz.html`）
- **ブランチ並列可視化**: スケール（`P3/8`, `P4/16`, `P5/32`）ごとに Box 枝（`cv2`）・Class 枝（`cv3`）・Mask 係数 / Pose 枝（`cv4`）・ProtoNet（`proto`）の中間出力と 3 スケール横並び比較マトリクスを表示。
- **ONNX 原始演算 / PyTorch 関数レベル展開切替**: 上部トグルで **ONNX 原始演算**（`*.onnx` の Head 層と完全同一の `Conv (BN融合) → Sigmoid → Mul`、`dfl`、`Proto26`、最終 `Concat` 等と Attributes・重み統計）と **PyTorch 関数**（`F.conv2d → F.batch_norm → F.silu`、`Tensor.view → Tensor.softmax → F.conv2d` 等）を切り替え、出力マップ・値分布ヒストグラム・ステップ比較表を確認できます。
- **タスク別の詳細インスペクタ**:
  - **Detect / Segment**: 80 クラス選択と `cv2` / `cv3` / `cv4` / `ProtoNet` 内の逆伝播寄与、32ch マスク係数グラフとベースマスク合成結果。
  - **Pose**: COCO 17 関節の選択（`dx` / `dy` オフセット・可視確信度・`cv4` 内 HiResCAM）と検出人物ごとの 17 関節信頼度バー。

---

## 好きな画像で試す（ブラウザ内推論）

`yolo11_viz.html` では「画像を読み込む」ボタン・ドラッグ＆ドロップ・貼り付け（`Ctrl+V`）で任意の画像を差し替えられます。推論は [onnxruntime-web](https://onnxruntime.ai/) によりブラウザ内で完結し、画像は外部に送信されません。

ローカル環境でブラウザ内推論を使う場合は、`file://` ではなく HTTP サーバー経由で開いてください。

```sh
uv run python -m http.server -d docs
# http://localhost:8000/yolo11_viz.html
```

---

## データ再生成・ビルド方法

[uv](https://docs.astral.sh/uv/) を使って各モデルの重みから JSON データと単一ファイル HTML を再生成できます（デフォルト画像は `assets/test.jpg`、重みは `weights/` に保存されます）。

```sh
uv venv
uv pip install ultralytics

# 1. モデル全体の特徴マップ・HiResCAM・PyTorch / ONNX 演算トレースを抽出
#    --model: yolo11 / yolo11_seg / yolo11_pose / yolo12 / yolov8 / yolov8_seg / yolov8_pose /
#             yolov8_cls / yolov9 / yolov10 / yolo26 / yolo26_seg / yolo26_pose /
#             yolo26_depth / yolo26_sem / rtdetr_l
uv run python scripts/extract.py --model yolo11
uv run python scripts/trace_ops.py --model yolo11
uv run python scripts/trace_onnx.py --model yolo11   # 全モデル一括は --all

# 2. Head 専用データ（PyTorch 関数レベル含む）を抽出
uv run python scripts/extract_detect.py --model yolo11          # yolov8 / yolov9 / yolov10 / yolo11 / yolo12 / yolo26
uv run python scripts/extract_segment_head.py --model yolo11_seg  # yolov8_seg / yolo11_seg / yolo26_seg
uv run python scripts/extract_pose_head.py --model yolo11_pose    # yolov8_pose / yolo11_pose / yolo26_pose

# 3. src/ と data/ を結合して docs/ 配下に全 *_viz.html を生成
uv run python scripts/build.py

# 4. （任意）YOLO11n ブラウザ推論用 ONNX モデルを docs/ に書き出す
uv pip install onnx
uv run python scripts/export_onnx.py
```

---

## ファイル構成

```text
.
├── README.md
├── assets/
│   └── test.jpg                      # 事前計算用のデフォルト入力画像
├── docs/                             # GitHub Pages 公開ディレクトリ（source: /docs）
│   ├── index.html                    # yolo11_viz.html へリダイレクト
│   ├── yolo11n_viz.onnx              # YOLO11n ブラウザ推論用 ONNX（全中間層・注意行列付き）
│   └── *_viz.html                    # 完成 HTML（全体モデル 16 ページ + Head 専用 12 ページ）
├── src/                              # フロントエンドソース（scripts/build.py が単一 HTML に結合）
│   ├── shared/                       # 共通スタイル・描画・80ch/17関節選択 UI（base.css / common.js）
│   ├── main/                         # モデル全体ページ（index.html / style.css / app.js / infer.js）
│   └── head/                         # Head 専用ページ（Detect / Segment / Pose 共通）
├── scripts/                          # データ抽出・ビルド用 Python スクリプト
│   ├── common.py                     # モデル定義・画像エンコード・NMS・PyTorch 関数分解ヘルパー
│   ├── extract.py                    # 全層特徴マップ・HiResCAM・注意・検出/マスク/骨格の抽出
│   ├── trace_ops.py                  # 順伝播の PyTorch 演算トレースと途中出力の保存
│   ├── trace_onnx.py                 # *.onnx と完全同一の ONNX 原始演算グラフを抽出
│   ├── extract_detect.py             # Detect Head（v8 / v9 / v10 / 11 / 26）の中間層＋関数抽出
│   ├── extract_segment_head.py       # Segment / Segment26 Head（v8 / 11 / 26）の中間層＋関数抽出
│   ├── extract_pose_head.py          # Pose / Pose26 Head（v8 / 11 / 26）の中間層＋関数抽出
│   ├── export_onnx.py                # ブラウザ推論用 ONNX エクスポート
│   └── build.py                      # 全 HTML を docs/ にビルド
├── data/                             # 事前計算済み JSON データ（全モデル data/<model>/ で統一）
│   ├── yolov8/ / yolov8_seg/ / yolov8_pose/ / yolov8_cls/
│   ├── yolov9/ / yolov10/
│   ├── yolo11/ / yolo11_seg/ / yolo11_pose/
│   ├── yolo12/
│   ├── yolo26/ / yolo26_seg/ / yolo26_pose/ / yolo26_depth/ / yolo26_sem/
│   └── rtdetr_l/
└── weights/                          # 学習済み .pt 重みキャッシュ（.gitignore 対象）
```

---

## ライセンス・出典

- 可視化対象の YOLO モデル定義および学習済み重みは [Ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0）に基づきます。
- デフォルト入力画像 `assets/test.jpg` はフリー素材サイト [ぱくたそ（PAKUTASO）](https://www.pakutaso.com/) の写真素材を使用しています。
