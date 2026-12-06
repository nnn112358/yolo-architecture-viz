"""src/ と data/ を結合し、各 YOLO モデルの *_viz.html と Head 可視化ページを出力する。"""
import pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import MODELS

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
SHARED = SRC / "shared"
DATA = ROOT / "data"


def read(path):
    return path.read_text(encoding="utf-8")


def wrap_html(title, css, html, js):
    return (
        "<!doctype html>\n"
        '<html lang="ja"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        f"<title>{title}</title>\n"
        f"<style>\n{css}</style>\n"
        "</head><body>\n"
        f"{html}\n"
        f"<script>\n{js}</script>\n"
        "</body></html>\n"
    )


def build_page(out_name, title, page_dir, js_files, replacements):
    pdir = SRC / page_dir
    css = read(SHARED / "base.css") + "\n" + read(pdir / "style.css")
    html = read(pdir / "index.html")
    js = read(SHARED / "common.js") + "\n" + "\n".join(read(pdir / f) for f in js_files)
    for token, data_path in replacements.items():
        js = js.replace(token, read(data_path))
    full = wrap_html(title, css, html, js)
    out = ROOT / out_name
    out.write_text(full, encoding="utf-8")
    print("ok", out.name, len(full) // 1024, "KB")


if __name__ == "__main__":
    for cfg in MODELS.values():
        ddir = ROOT / cfg["data_dir"]
        if not (ddir / "data.json").exists():
            continue
        build_page(
            cfg["out_html"],
            f"{cfg['title']} 計算モデル — 層の図・PyTorch コード・実際の値",
            "main",
            ["app.js", "infer.js"],
            {"/*__DATA__*/": ddir / "data.json", "/*__OPS__*/": ddir / "ops.json", "/*__UNITVALS__*/": ddir / "units.json"},
        )
    if (DATA / "detect_data.json").exists():
        build_page(
            "yolo11n_detect_head_viz.html",
            "YOLO11n Detect Head — 各中間層の可視化",
            "detect",
            ["app.js"],
            {"/*__HEAD_DATA__*/": DATA / "detect_data.json"},
        )
    if (DATA / "segment_head_data.json").exists():
        build_page(
            "yolo11n_segment_head_viz.html",
            "YOLO11n-seg Segment Head — 各中間層の可視化",
            "detect",
            ["app.js"],
            {"/*__HEAD_DATA__*/": DATA / "segment_head_data.json"},
        )
    if (DATA / "pose_head_data.json").exists():
        build_page(
            "yolo11n_pose_head_viz.html",
            "YOLO11n-pose Pose Head — 各中間層の可視化",
            "detect",
            ["app.js"],
            {"/*__HEAD_DATA__*/": DATA / "pose_head_data.json"},
        )
