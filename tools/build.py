"""template.html に data.json を埋め込み、公開用（本文のみ）とローカル用（完全な HTML）を出力する。"""
import json, sys, pathlib
root = pathlib.Path(__file__).resolve().parent
tpl = (root / "template.html").read_text(encoding="utf-8")
data = (root / "data.json").read_text(encoding="utf-8")
body = tpl.replace("/*__DATA__*/", data).replace("/*__OPS__*/", (root / "ops.json").read_text(encoding="utf-8")).replace("/*__UNITVALS__*/", (root / "units.json").read_text(encoding="utf-8"))
out = root.parent
(out / "yolo11_viz.artifact.html").write_text(body.replace("/*__CAN_INFER__*/true", "false"), encoding="utf-8")
head = '<!doctype html>\n<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"><style>body{margin:0}[hidden]{display:none!important}img{max-width:100%}</style>\n'
(out / "yolo11_viz.html").write_text(head + body.replace("</style>", "</style>\n</head><body>", 1) + "\n</body></html>\n", encoding="utf-8")
print("ok", len(body) // 1024, "KB")
