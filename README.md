# YOLO11n 解剖図

[bbycroft.net/llm](https://bbycroft.net/llm) の LLM 可視化にならって、YOLO11n の 23 層を 3D のテンソルブロックとして並べ、章ごとに解説するページです。

- ブロック 1 つが特徴マップ 1 つ。正面の大きさが解像度、奥行きがチャンネル数
- 正面の模様は、バス画像（ultralytics 同梱の `bus.jpg`）を実際に流したときのその層の反応
- ブロックをクリックすると、中身が PyTorch の演算単位（`torch.conv2d`、`Tensor.chunk`、`torch.cat` など）に展開され、モジュールのパス（`model.2.m.0.cv1` など）と ultralytics のソース行が表示される
- 章: 入力 / Stem / C3k2 / バックボーン / SPPF / C2PSA（自己注意） / ネック（FPN・PAN） / Detect / DFL / NMS

公開ページ: https://nnn112358.github.io/yolo11-viz/

## 好きな画像で試す

「画像を選ぶ」ボタンか、3D 画面へのドラッグ＆ドロップで画像を差し替えられます。推論はブラウザ内（[onnxruntime-web](https://onnxruntime.ai/)）で行い、画像はどこにも送信しません。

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
uv run python tools/trace_ops.py tools/ops.json   # PyTorch 演算の対応表
uv run python tools/build.py                     # tools/template.html にデータを埋め込んで yolo11_viz.html を出力
uv pip install onnx
uv run python tools/export_onnx.py yolo11n_viz.onnx  # ブラウザ推論用モデル（中間層・注意行列も出力）
```

| ファイル | 役割 |
| --- | --- |
| `tools/extract.py` | YOLO11n を実行し、各層の特徴マップ・注意マップ・検出ヘッドの出力・DFL・NMS 前後の箱を `data.json` に保存 |
| `tools/template.html` | ページ本体（three.js r128） |
| `tools/build.py` | テンプレートにデータを埋め込む |
| `tools/export_onnx.py` | 全中間層・検出ヘッドの生出力・C2PSA の注意行列を出力する ONNX を書き出す |
| `tools/trace_ops.py` | 順伝播で呼ばれる PyTorch 演算をモジュール・ソース行・データの流れと対応付けて `ops.json` に保存 |
| `tools/dump_shapes.py` | 各層の出力形状とパラメータ数を表示する |

モデルと画像は [Ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0）のものです。
