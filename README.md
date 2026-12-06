# YOLO アーキテクチャ可視化（v8 / v9 / v10 / 11 / 11-seg / 11-pose / 26）

Ultralytics YOLO（YOLOv8n / YOLOv9t / YOLOv10n / YOLO11n / YOLO11n-seg / YOLO11n-pose / YOLO26n）の計算を、層の図・PyTorch のコード・実際の値の 3 つの画面で対応付けて見るページです。左上のナビゲーション（`v8 | v9 | v10 | 11 | 11-seg | 11-pose | 26`）から各モデル・タスクを切り替えられます。

- **左: 層の図**　L0〜L23 の 24 層を Backbone / FPN / PAN / Head の 4 列に並べる。点線は列をまたぐ合流（x4・x6・x10・x13 と Detect への入力）。各層の小さな画像はその層の出力（全クラス時は全チャンネルの |値| 平均、クラス選択時はそのクラスへの寄与）
- **右上: PyTorch のコード**　`x2 = self.model[2](x1)` のように順伝播を層ごとに書き下したもの。各行に層の仕様と出力の形
- **右下: 値**　選んだ層の出力の特徴マップ（上位 8 チャンネル）、C2PSA の注意の重み、Detect の確信度マップ・DFL の分布・NMS 前後の箱。**クラス（80ch）選択**（プルダウンまたは検索・並び替え付きの「80ch 一覧」パネル）で全 80 クラス（ch 0〜79）から任意のクラスを選ぶと、中間層（HiResCAM と寄与上位チャンネル）・C2PSA 自己注意・Detect（解像度別確信度・NMS・DFL・展開後の 80ch 演算）・全層一覧が連動して切り替わる
- 層をダブルクリック（またはコードの行末の ⊞）すると、その層が実際に呼ばれる PyTorch の演算に展開される。演算を選ぶと、モジュールのパス・`nn.Conv2d(...)` の定義・入出力の形・ultralytics のソース行が出る
- 図・コード・値のどこで選んでも、ほかの 2 つが連動する。↑↓ キーで層（展開中は演算）を移動、Enter で展開

公開ページ: https://nnn112358.github.io/yolo-architecture-viz/

## 好きな画像で試す

「画像を読み込む」ボタン、ドラッグ＆ドロップ、貼り付け（Ctrl+V）で画像を差し替えられます。推論はブラウザ内（[onnxruntime-web](https://onnxruntime.ai/)）で行い、画像はどこにも送信しません。

ローカルで試すときは、ファイルを直接開くと推論できないので HTTP サーバー経由で開いてください。

```sh
uv run python -m http.server
# http://localhost:8000/yolo11_viz.html
```

## 作り直す

[uv](https://docs.astral.sh/uv/) を使います。

```sh
uv venv
uv pip install ultralytics
uv run python scripts/extract.py                  # YOLO11n の中間データとクラス別寄与を data/data.json に書き出す
uv run python scripts/extract.py --model yolo11_seg # 他モデルも指定可（yolo11_seg / yolo11_pose / yolo26 / yolov8 / yolov9 / yolov10）
uv run python scripts/extract_detect.py             # YOLO11n Detect Head を data/detect_data.json に書き出す（--model で v8/v9/v10/26 も対応）
uv run python scripts/extract_segment_head.py       # YOLO11n-seg Segment Head の各中間層データを data/segment_head_data.json に書き出す
uv run python scripts/extract_pose_head.py          # YOLO11n-pose Pose Head の各中間層データを data/pose_head_data.json に書き出す
uv run python scripts/trace_ops.py                  # PyTorch 演算の対応表と途中出力を data/ops.json・data/units.json に保存（--model 対応）
uv run python scripts/build.py                      # src/ と data/ を結合して各モデルの *_viz.html と Head 専用 HTML を出力
uv pip install onnx
uv run python scripts/export_onnx.py    # ブラウザ推論用モデル yolo11n_viz.onnx を書き出す
```

## ファイル構成

```
.
├── index.html               # 公開ページの入口（yolo11_viz.html へリダイレクト）
├── yolo11_viz.html          # 完成 HTML（YOLO11n L0–L23・ブラウザ推論あり）
├── yolo11_seg_viz.html      # 完成 HTML（YOLO11n-seg L0–L23・ProtoNet 32ch マスク可視化）
├── yolo11_pose_viz.html     # 完成 HTML（YOLO11n-pose L0–L23・COCO 17 キーポイント骨格可視化）
├── yolo26_viz.html          # 完成 HTML（YOLO26n L0–L23・DFL なし直接回帰対応）
├── yolov8_viz.html          # 完成 HTML（YOLOv8n L0–L22）
├── yolov9_viz.html          # 完成 HTML（YOLOv9t L0–L22）
├── yolov10_viz.html         # 完成 HTML（YOLOv10n L0–L23・PSA / SCDown / v10Detect）
├── yolov8n_detect_head_viz.html  # 完成 HTML（YOLOv8n Detect Head · PyTorch 関数分解対応）
├── yolov9t_detect_head_viz.html  # 完成 HTML（YOLOv9t Detect Head · PyTorch 関数分解対応）
├── yolov10n_detect_head_viz.html # 完成 HTML（YOLOv10n v10Detect Head · PyTorch 関数分解対応）
├── yolo11n_detect_head_viz.html  # 完成 HTML（YOLO11n Detect Head · PyTorch 関数分解対応）
├── yolo11n_segment_head_viz.html # 完成 HTML（YOLO11n-seg Segment Head · ProtoNet & 関数分解対応）
├── yolo11n_pose_head_viz.html    # 完成 HTML（YOLO11n-pose Pose Head · 17 関節 & 関数分解対応）
├── yolo26n_detect_head_viz.html  # 完成 HTML（YOLO26n Detect Head · DFL なし直接回帰 & 関数分解対応）
├── yolo11n_viz.onnx         # ブラウザ推論用 ONNX（全中間層・注意行列・生出力付き）
├── src/                     # フロントエンドのソース（build.py がインライン結合）
│   ├── shared/              # 両ページ共通のスタイル・描画・80ch クラス選択（base.css / common.js）
│   ├── main/                # モデル全体ページ（index.html / style.css / app.js / infer.js）
│   └── detect/              # Detect / Segment / Pose Head 専用ページ（index.html / style.css / app.js）
├── scripts/                 # データ抽出・ビルド用 Python スクリプト
│   ├── common.py            # モデル読み込み・画像エンコード・NMS デコード等の共通処理
│   ├── extract.py           # 各層の特徴マップ・HiResCAM・注意・検出ヘッド出力を data/data.json に保存
│   ├── extract_detect.py    # YOLO11n Detect Head の全中間層（cv2 / cv3 / DFL / Sigmoid）を保存
│   ├── extract_segment_head.py # YOLO11n-seg Segment Head の全中間層（cv2 / cv3 / cv4 / ProtoNet）を保存
│   ├── extract_pose_head.py # YOLO11n-pose Pose Head の全中間層（cv2 / cv3 / cv4 / 17 関節）を保存
│   ├── trace_ops.py         # PyTorch 演算トレースと途中出力を data/ops.json・data/units.json に保存
│   ├── export_onnx.py       # ブラウザ推論用 ONNX を書き出す
│   └── build.py             # src/ と data/ を結合して HTML を生成
└── data/                    # 事前計算済みデータ（test.jpg）
    ├── data.json / ops.json / units.json / detect_data.json / segment_head_data.json / pose_head_data.json
    ├── yolo11_seg/          # YOLO11n-seg 用データ
    ├── yolo11_pose/         # YOLO11n-pose 用データ
    ├── yolo26/              # YOLO26n 用データ
    ├── yolov8/              # YOLOv8n 用データ
    ├── yolov9/              # YOLOv9t 用データ
    └── yolov10/             # YOLOv10n 用データ
```

モデルと画像は [Ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0）のものです。
