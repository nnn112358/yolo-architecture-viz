# YOLO Architecture Viz

Ultralytics **YOLO（v3-tiny / v5 / v8 / v9 / v10 / 11 / 12 / 26 / YOLOE）** および **RT-DETR** の順伝播を、**構造図・順伝播ソースコード・実際のテンソル値**の 3 ペインで対応付けて探索できる静的 HTML 可視化ツールです。

- **公開デモ（GitHub Pages）**: https://nnn112358.github.io/yolo-architecture-viz/
- **収録ページ数**: **全 48 ページ**（全体モデル **29** ページ + Head 専用 **19** ページ）
- **対応タスク**: Detect / Segment / Pose / OBB（回転検出）/ Classify / Depth / Semantic / Text / OpenImages V7 / YOLOE Prompt-Free / RT-DETR

---

## 特徴（3 ペイン連動 + ONNX / PyTorch 切替）

全体モデル（`*_viz.html`）・Head 専用ページ（`*_head_viz.html`）ともに同じ 3 ペイン構成で操作できます。

| ペイン | 表示内容 | 主な操作 |
| :--- | :--- | :--- |
| **左：構造図（SVG）** | Backbone / FPN / PAN / Head の層・スキップ接続・中間特徴マップ（Head ページは `cv2`/`cv3`/`cv4`/`proto` 等の並列ブランチ） | クリックで選択、ダブルクリック / `⊞` で展開、サムネイルサイズ調整 |
| **右上：順伝播コード** | `forward()` を層・ステージごとに書き下した構文ハイライト付きコード | 行クリックで図・値ペインと双方向同期、行末 `⊞` で内部演算をインライン展開 |
| **右下：実際の値** | 各層の特徴マップ・上位チャンネル・値分布ヒストグラム・HiResCAM 寄与・自己注意重み・タスク別出力 | クラス / 関節選択、`選択した層` / `全層一覧` / `3 スケール比較` 切替 |

### ONNX 原始演算 / PyTorch 推論トレース切替
- 上部の **ONNX / PyTorch** トグルで展開時の演算粒度をいつでも切り替えられます。
  - **ONNX モード**: `*.onnx` と完全同一の原始演算（`Conv`, `Sigmoid`, `Mul`, `Resize`, `Concat`, `GridSample` 等）と Attributes・入出力形状・重み統計を表示。
  - **PyTorch モード**: 推論時と同じ **Conv + BatchNorm 融合済み**の PyTorch 関数ステップ（`F.conv2d → F.silu` 等、`F.batch_norm` 残存なし）を表示。

### キーボード操作
| キー | 動作 |
| :--- | :--- |
| `↑` / `↓` | 層・ステージ（展開中は内部演算）を移動 |
| `Enter` | 選択中の層・ステージを展開 / 折りたたみ |
| `1` / `2` / `3` | Head ページでスケール切替（`P3/8`・`P4/16`・`P5/32`） |

---

## 対応モデル・ページ一覧（全 29 モデル + Head 専用 19 ページ）

各ページ上部のナビゲーションバーから、全モデルおよび対応する Head 詳細ページへ相互に移動できます。

### 1. YOLO26 シリーズ（最新世代 · DFL なし直接 4 辺回帰）
| モデル | タスク | 全体モデル | Head 詳細 | 主な特徴 |
| :--- | :--- | :--- | :--- | :--- |
| **YOLO26n** | Detect | [yolo26_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26_viz.html) | [yolo26n_detect_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26n_detect_head_viz.html) | 24 層 · `reg_max=1`（DFL なし）· `C3k2+PSA` |
| **YOLO26n-seg** | Segment | [yolo26_seg_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26_seg_viz.html) | [yolo26n_segment_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26n_segment_head_viz.html) | `Segment26` · `Proto26` 3 スケール融合 |
| **YOLO26n-pose** | Pose | [yolo26_pose_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26_pose_viz.html) | [yolo26n_pose_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26n_pose_head_viz.html) | `Pose26` · 85ch 共有 `cv4` + 直接オフセット |
| **YOLO26n-obb** | OBB | [yolo26_obb_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26_obb_viz.html) | [yolo26n_obb_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26n_obb_head_viz.html) | `OBB26` · 回転角 `θ` 回帰（DOTA 15 クラス） |
| **YOLO26n-cls** | Classify | [yolo26_cls_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26_cls_viz.html) | — | 11 層 · ImageNet 1000 クラス分類 (`224×224`) |
| **YOLO26n-depth** | Depth | [yolo26_depth_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26_depth_viz.html) | [yolo26n_depth_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26n_depth_head_viz.html) | 単眼深度推定（FPN 融合 + `ConvTranspose ↑2`） |
| **YOLO26n-sem** | Semantic | [yolo26_sem_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26_sem_viz.html) | [yolo26n_sem_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26n_sem_head_viz.html) | 18 層 · PAN なし · Cityscapes 19 クラス |
| **YOLO26n-text** | OBB / Text | [yolo26_text_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo26_text_viz.html) | — | `OBB26` · シーンテキスト回転検出（1 クラス） |
| **YOLOE-26n-seg-pf** | Open-Vocab Seg | [yoloe_26_seg_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yoloe_26_seg_viz.html) | — | `YOLOESegment26` · Prompt-Free 4,585 クラス |

### 2. YOLO11 / YOLO12 シリーズ
| モデル | タスク | 全体モデル | Head 詳細 | 主な特徴 |
| :--- | :--- | :--- | :--- | :--- |
| **YOLO11n** | Detect | [yolo11_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo11_viz.html) | [yolo11n_detect_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo11n_detect_head_viz.html) | 24 層 · `C3k2` / `C2PSA` · DWConv `cv3` · **ブラウザ推論対応** |
| **YOLO11n-seg** | Segment | [yolo11_seg_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo11_seg_viz.html) | [yolo11n_segment_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo11n_segment_head_viz.html) | `Segment` · DWConv `cv3` + `Proto` 32 マスク |
| **YOLO11n-pose** | Pose | [yolo11_pose_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo11_pose_viz.html) | [yolo11n_pose_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo11n_pose_head_viz.html) | `Pose` · DWConv `cv3` + COCO 17 関節骨格 |
| **YOLO11n-obb** | OBB | [yolo11_obb_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo11_obb_viz.html) | [yolo11n_obb_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo11n_obb_head_viz.html) | `OBB` · `cv4` 角度枝（DOTA 15 クラス） |
| **YOLO11n-cls** | Classify | [yolo11_cls_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo11_cls_viz.html) | — | 11 層 · ImageNet 1000 クラス分類 (`224×224`) |
| **YOLO11n-gray** | Detect (1ch) | [yolo11_gray_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo11_gray_viz.html) | — | 1ch グレースケール入力 `(1,1,640,640)` |
| **YOLOE-11s-seg-pf** | Open-Vocab Seg | [yoloe_11_seg_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yoloe_11_seg_viz.html) | — | `YOLOESegment` · Prompt-Free 4,585 クラス |
| **YOLO12n** | Detect | [yolo12_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo12_viz.html) | [yolo12n_detect_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo12n_detect_head_viz.html) | 22 層 · **Area Attention (`A2C2f` / `AAttn`)** · SPPF なし |

### 3. YOLOv8 シリーズ
| モデル | タスク | 全体モデル | Head 詳細 | 主な特徴 |
| :--- | :--- | :--- | :--- | :--- |
| **YOLOv8n** | Detect | [yolov8_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov8_viz.html) | [yolov8n_detect_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov8n_detect_head_viz.html) | 23 層 · `C2f` · 標準 3×3 Conv `cv3` · DFL |
| **YOLOv8n-seg** | Segment | [yolov8_seg_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov8_seg_viz.html) | [yolov8n_segment_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov8n_segment_head_viz.html) | `Segment` · `Proto` 32 ベースマスク (`160×160`) |
| **YOLOv8n-pose** | Pose | [yolov8_pose_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov8_pose_viz.html) | [yolov8n_pose_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov8n_pose_head_viz.html) | `Pose` · COCO 17 関節骨格 (`51ch`) |
| **YOLOv8n-obb** | OBB | [yolov8_obb_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov8_obb_viz.html) | [yolov8n_obb_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov8n_obb_head_viz.html) | `OBB` · 回転矩形 + 角度 `θ`（DOTA 15 クラス） |
| **YOLOv8n-cls** | Classify | [yolov8_cls_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov8_cls_viz.html) | [yolov8n_cls_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov8n_cls_head_viz.html) | 10 層 · `GlobalAveragePool` + ImageNet 1000 クラス |
| **YOLOv8n-oiv7** | Detect (601ch) | [yolov8_oiv7_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov8_oiv7_viz.html) | — | Open Images V7 601 クラス検出 |

### 4. クラシック & 派生 YOLO（v3-tiny / v5 / v9 / v10）
| モデル | タスク | 全体モデル | Head 詳細 | 主な特徴 |
| :--- | :--- | :--- | :--- | :--- |
| **YOLOv3-tinyu** | Detect | [yolov3_tiny_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov3_tiny_viz.html) | — | 21 層 · `MaxPool2d` · **2 スケール Detect**（P4/P5, 2,000 アンカー） |
| **YOLOv5nu** | Detect | [yolov5_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov5_viz.html) | — | 25 層 · `C3` + `SPPF` + Anchor-Free `Detect` |
| **YOLOv9t** | Detect | [yolov9_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov9_viz.html) | [yolov9t_detect_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov9t_detect_head_viz.html) | 23 層 · `ELAN1` / `AConv` / `RepNCSPELAN4` / `SPPELAN` |
| **YOLOv9c-seg** | Segment | [yolov9_seg_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov9_seg_viz.html) | — | 23 層 · `ADown` / `RepNCSPELAN4` + `Segment` |
| **YOLOv10n** | Detect | [yolov10_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov10_viz.html) | [yolov10n_detect_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolov10n_detect_head_viz.html) | 24 層 · `SCDown` / `PSA` / `C2fCIB` / `v10Detect` |

### 5. Transformer 系（RT-DETR）
| モデル | タスク | 全体モデル | Head 詳細 | 主な特徴 |
| :--- | :--- | :--- | :--- | :--- |
| **RT-DETR-L** | DETR | [rtdetr_l_viz.html](https://nnn112358.github.io/yolo-architecture-viz/rtdetr_l_viz.html) | [rtdetr_l_head_viz.html](https://nnn112358.github.io/yolo-architecture-viz/rtdetr_l_head_viz.html) | 29 層 · `HGNetv2` + 8-head `AIFI` + 6 層 `RTDETRDecoder`（300 クエリ · NMS 不要） |

---

## 好きな画像で試す（ブラウザ内推論）

[yolo11_viz.html](https://nnn112358.github.io/yolo-architecture-viz/yolo11_viz.html) では、**「画像を読み込む」ボタン・ドラッグ＆ドロップ・貼り付け（`Ctrl+V`）**で任意の画像を差し替えられます。推論は [onnxruntime-web](https://onnxruntime.ai/) によりブラウザ内で完結し、画像は外部へ送信されません。

ローカル環境で開く場合は、`file://` ではなく HTTP サーバー経由でアクセスしてください。

```sh
uv run python -m http.server -d docs
# http://localhost:8000/yolo11_viz.html
```

---

## データ再生成・ビルド方法

[uv](https://docs.astral.sh/uv/) を使って学習済み `.pt` 重みから JSON と単一 HTML を再生成できます（デフォルト入力は `assets/test.jpg`、重みキャッシュは `weights/` に保存されます）。

```sh
uv venv
uv pip install ultralytics onnx onnxslim

# 1. モデル全体の特徴マップ・HiResCAM・PyTorch / ONNX 演算トレースを抽出（--all で全 29 モデル一括）
uv run python scripts/extract.py --model yolo11
uv run python scripts/trace_ops.py --model yolo11
uv run python scripts/trace_onnx.py --model yolo11

# 2. Head 専用データ（Conv+BN 融合済み PyTorch 関数分解）を抽出（各スクリプト --all 対応）
uv run python scripts/extract_detect.py --model yolo11           # Detect / v10Detect (6 モデル)
uv run python scripts/extract_segment_head.py --model yolo11_seg # Segment / Segment26 (3 モデル)
uv run python scripts/extract_pose_head.py --model yolo11_pose   # Pose / Pose26 (3 モデル)
uv run python scripts/extract_obb_head.py --model yolo11_obb     # OBB / OBB26 (3 モデル)
uv run python scripts/extract_special_head.py --all              # Classify / Depth / Semantic / RT-DETR (4 モデル)

# 3. src/ と data/ を結合して docs/ へ全 48 ページをビルド
uv run python scripts/build.py

# 4. （任意）YOLO11n ブラウザ推論用 ONNX を書き出す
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
│   └── *_viz.html                    # 完成 HTML（全体モデル 29 + Head 専用 19 = 48 ページ）
├── src/                              # フロントエンド（scripts/build.py が単一 HTML へ結合）
│   ├── shared/                       # 共通スタイル・描画・クラス/関節ピッカー・ONNX インスペクタ
│   │   ├── base.css
│   │   └── common.js
│   ├── main/                         # モデル全体ページ（機能別モジュール分割）
│   │   ├── index.html / style.css
│   │   └── state.js / diagram.js / code.js / views.js / paint.js / app.js / infer.js
│   └── head/                         # Head 専用ページ（Detect / Seg / Pose / OBB / 特殊 Head 共通）
│       ├── index.html / style.css
│       └── state.js / diagram.js / code.js / views.js / paint.js / app.js
├── scripts/                          # データ抽出・ビルド用 Python スクリプト
│   ├── models.py                     # 全 29 モデルの定義・レイアウト・ナビ順
│   ├── common.py                     # Conv+BN 融合・画像エンコード・NMS / 回転 NMS・関数分解ヘルパー
│   ├── extract.py                    # 全層特徴マップ・HiResCAM・注意・各タスク出力の抽出
│   ├── trace_ops.py                  # Conv+BN 融合済み PyTorch 演算トレースと途中出力の保存
│   ├── trace_onnx.py                 # *.onnx と完全同一の ONNX 原始演算グラフを抽出
│   ├── extract_detect.py             # Detect / v10Detect Head 抽出
│   ├── extract_segment_head.py       # Segment / Segment26 Head 抽出
│   ├── extract_pose_head.py          # Pose / Pose26 Head 抽出
│   ├── extract_obb_head.py           # OBB / OBB26 Head 抽出
│   ├── extract_special_head.py       # Classify / Depth / Semantic / RTDETRDecoder Head 抽出
│   ├── export_onnx.py                # ブラウザ推論用 ONNX エクスポート
│   └── build.py                      # 全 48 HTML ページを docs/ にビルド
├── data/                             # 事前計算済み JSON（29 モデル分: data/<model>/）
└── weights/                          # 学習済み .pt 重みキャッシュ（.gitignore 対象）
```

---

## ライセンス・出典

- 可視化対象のモデル定義および学習済み重みは [Ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0）に基づきます。
- デフォルト入力画像 `assets/test.jpg` はフリー素材サイト [ぱくたそ（PAKUTASO）](https://www.pakutaso.com/) の写真素材を使用しています。
