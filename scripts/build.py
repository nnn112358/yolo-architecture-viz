"""src/ と data/ を結合し、各 YOLO モデルの *_viz.html と Head 可視化ページを docs/ へ出力する。"""
import pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import DOCS_DIR, MODELS

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
SHARED = SRC / "shared"
DATA = ROOT / "data"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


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
    out = DOCS_DIR / out_name
    out.write_text(full, encoding="utf-8")
    print("ok", out.relative_to(ROOT), len(full) // 1024, "KB")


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
            {"/*__DATA__*/": ddir / "data.json", "/*__OPS__*/": ddir / "ops.json", "/*__UNITVALS__*/": ddir / "units.json", "/*__ONNX_OPS__*/": ddir / "onnx_ops.json"},
        )
    HEAD_PAGES = [
        ("yolov8n_detect_head_viz.html", "YOLOv8n Detect Head — 各中間層の可視化", DATA / "yolov8" / "detect_data.json"),
        ("yolov8n_segment_head_viz.html", "YOLOv8n-seg Segment Head — 各中間層の可視化", DATA / "yolov8_seg" / "segment_head_data.json"),
        ("yolov8n_pose_head_viz.html", "YOLOv8n-pose Pose Head — 各中間層の可視化", DATA / "yolov8_pose" / "pose_head_data.json"),
        ("yolov9t_detect_head_viz.html", "YOLOv9t Detect Head — 各中間層の可視化", DATA / "yolov9" / "detect_data.json"),
        ("yolov10n_detect_head_viz.html", "YOLOv10n v10Detect Head — 各中間層の可視化", DATA / "yolov10" / "detect_data.json"),
        ("yolo11n_detect_head_viz.html", "YOLO11n Detect Head — 各中間層の可視化", DATA / "yolo11" / "detect_data.json"),
        ("yolo11n_segment_head_viz.html", "YOLO11n-seg Segment Head — 各中間層の可視化", DATA / "yolo11_seg" / "segment_head_data.json"),
        ("yolo11n_pose_head_viz.html", "YOLO11n-pose Pose Head — 各中間層の可視化", DATA / "yolo11_pose" / "pose_head_data.json"),
        ("yolo26n_detect_head_viz.html", "YOLO26n Detect Head — 各中間層の可視化", DATA / "yolo26" / "detect_data.json"),
        ("yolo26n_segment_head_viz.html", "YOLO26n-seg Segment26 Head — 各中間層の可視化", DATA / "yolo26_seg" / "segment_head_data.json"),
        ("yolo26n_pose_head_viz.html", "YOLO26n-pose Pose26 Head — 各中間層の可視化", DATA / "yolo26_pose" / "pose_head_data.json"),
    ]
    for out_name, title, dpath in HEAD_PAGES:
        if dpath.exists():
            build_page(out_name, title, "head", ["app.js"], {"/*__HEAD_DATA__*/": dpath})
