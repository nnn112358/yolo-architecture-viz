# YOLO11n 計算モデル

YOLO11n（ultralytics）の計算を、層の図・PyTorch のコード・実際の値の 3 つの画面で対応付けて見るページです。

- **左: 層の図**　L0〜L23 の 24 層を Backbone / FPN / PAN / Head の 4 列に並べる。点線は列をまたぐ合流（x4・x6・x10・x13 と Detect への入力）。各層の小さな画像はその層の出力（全チャンネルの |値| 平均）
- **右上: PyTorch のコード**　`x2 = self.model[2](x1)` のように順伝播を層ごとに書き下したもの。各行に層の仕様と出力の形
- **右下: 値**　選んだ層の出力の特徴マップ（上位 8 チャンネル）、C2PSA の注意の重み、Detect の確信度マップ・DFL の分布・NMS 前後の箱
- 層をダブルクリック（またはコードの行末の ⊞）すると、その層が実際に呼ばれる PyTorch の演算に展開される。例: `t1_0, t1_1 = t0.chunk(2, 1)`、`t2 = F.silu(F.batch_norm(F.conv2d(t1_1, m.0.cv1.conv.weight, padding=1), m.0.cv1.bn))`。演算を選ぶと、モジュールのパス・`nn.Conv2d(...)` の定義・入出力の形・ultralytics のソース行が出る
- 図・コード・値のどこで選んでも、ほかの 2 つが連動する。↑↓ キーで層（展開中は演算）を移動、Enter で展開

公開ページ: https://nnn112358.github.io/yolo11-viz/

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
uv run python tools/extract.py tools/data.json   # モデルを動かして中間データを書き出す（yolo11n.pt は自動ダウンロード）
uv run python tools/trace_ops.py tools/ops.json tools/units.json   # PyTorch 演算の対応表と、演算ごとの実際の出力
uv run python tools/build.py                     # tools/template.html にデータを埋め込んで yolo11_viz.html を出力
uv pip install onnx
uv run python tools/export_onnx.py yolo11n_viz.onnx  # ブラウザ推論用モデル（中間層・注意行列も出力）
```

| ファイル | 役割 |
| --- | --- |
| `tools/extract.py` | YOLO11n を実行し、各層の特徴マップ・注意マップ・検出ヘッドの出力・DFL・NMS 前後の箱を `data.json` に保存 |
| `tools/template.html` | ページ本体（SVG の図・コード・値の 3 画面） |
| `tools/build.py` | テンプレートにデータを埋め込む |
| `tools/export_onnx.py` | 全中間層・検出ヘッドの生出力・C2PSA の注意行列を出力する ONNX を書き出す |
| `tools/trace_ops.py` | 順伝播で呼ばれる PyTorch 演算を記録し、モジュール・ソース行・データの流れと、実際の引数で書いた 1 行のコードを `ops.json` に、バスの写真での各演算の出力（特徴マップ・値の分布）を `units.json` に保存 |
| `tools/dump_shapes.py` | 各層の出力形状とパラメータ数を表示する |

モデルと画像は [Ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0）のものです。
