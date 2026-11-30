# YOLO11n 解剖図

[bbycroft.net/llm](https://bbycroft.net/llm) の LLM 可視化にならって、YOLO11n の 23 層を 3D のテンソルブロックとして並べ、章ごとに解説するページです。

- ブロック 1 つが特徴マップ 1 つ。正面の大きさが解像度、奥行きがチャンネル数
- 正面の模様は、バス画像（ultralytics 同梱の `bus.jpg`）を実際に流したときのその層の反応
- 章: 入力 / Stem / C3k2 / バックボーン / SPPF / C2PSA（自己注意） / ネック（FPN・PAN） / Detect / DFL / NMS

`yolo11_viz.html` をブラウザで開けば見られます（three.js は CDN から読み込み）。

## 作り直す

[uv](https://docs.astral.sh/uv/) を使います。

```sh
uv venv
uv pip install ultralytics
uv run python tools/extract.py tools/data.json   # モデルを動かして中間データを書き出す（yolo11n.pt は自動ダウンロード）
uv run python tools/build.py                     # tools/template.html にデータを埋め込んで yolo11_viz.html を出力
```

| ファイル | 役割 |
| --- | --- |
| `tools/extract.py` | YOLO11n を実行し、各層の特徴マップ・注意マップ・検出ヘッドの出力・DFL・NMS 前後の箱を `data.json` に保存 |
| `tools/template.html` | ページ本体（three.js r128） |
| `tools/build.py` | テンプレートにデータを埋め込む |
| `tools/dump_shapes.py` | 各層の出力形状とパラメータ数を表示する |

モデルと画像は [Ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0）のものです。
