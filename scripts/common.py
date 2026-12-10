"""YOLO11n データ抽出スクリプト群の共通ヘルパー。"""
import base64, os, pathlib
import cv2, numpy as np, torch
import ultralytics
from ultralytics import RTDETR, YOLO
from ultralytics.data.augment import LetterBox
try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    from ultralytics.utils.ops import non_max_suppression

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
WEIGHTS_DIR = REPO_ROOT / "weights"
DOCS_DIR = REPO_ROOT / "docs"
DEFAULT_IMAGE = ASSETS_DIR / "test.jpg"

# 各モデルのレイアウト・メタデータ定義（23 層系: v8/v9、24 層系: v10/11/26）
_COL24 = [0]*11 + [1]*6 + [2]*6 + [3]
_ROW24 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 7, 6, 5, 4, 3, 2, 3, 5, 6, 7, 9, 10, 4]
_COLS24 = ["BACKBONE (L0–L10)", "NECK · FPN 上向き (L11–L16)", "NECK · PAN 下向き (L17–L22)", "HEAD (L23)"]
_ROLES24 = {
    "4": "P3 として L15 でも使う", "6": "P4 として L12 でも使う", "10": "P5 として L21 でも使う", "13": "N4 として L18 でも使う",
    "16": "小さい物体用（80×80）として Detect へ", "19": "中くらいの物体用（40×40）として Detect へ", "22": "大きい物体用（20×20）として Detect へ",
}

_COL23 = [0]*10 + [1]*6 + [2]*6 + [3]
_ROW23 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 7, 6, 5, 4, 3, 2, 3, 5, 6, 7, 8, 9, 4]
_COLS23 = ["BACKBONE (L0–L9)", "NECK · FPN 上向き (L10–L15)", "NECK · PAN 下向き (L16–L21)", "HEAD (L22)"]
_ROLES23 = {
    "4": "P3 として L14 でも使う", "6": "P4 として L11 でも使う", "9": "P5 として L20 でも使う", "12": "N4 として L17 でも使う",
    "15": "小さい物体用（80×80）として Detect へ", "18": "中くらいの物体用（40×40）として Detect へ", "21": "大きい物体用（20×20）として Detect へ",
}

_COL22 = [0]*9 + [1]*6 + [2]*6 + [3]
_ROW22 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 3, 5, 6, 7, 8, 9, 4]
_COLS22 = ["BACKBONE (L0–L8)", "NECK · FPN 上向き (L9–L14)", "NECK · PAN 下向き (L15–L20)", "HEAD (L21)"]
_ROLES22 = {
    "4": "P3 として L13 でも使う", "6": "P4 として L10 でも使う", "8": "P5 として L19 でも使う", "11": "N4 として L16 でも使う",
    "14": "小さい物体用（80×80）として Detect へ", "17": "中くらいの物体用（40×40）として Detect へ", "20": "大きい物体用（20×20）として Detect へ",
}

_COL10_CLS = [0]*9 + [1]
_ROW10_CLS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 4]
_COLS10_CLS = ["BACKBONE (L0–L8)", "HEAD (L9)"]
_ROLES10_CLS = {"8": "最終特徴 (1,256,7,7) を Classify Head へ"}

_COL18_SEM = [0]*11 + [1]*6 + [2]
_ROW18_SEM = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 7, 6, 5, 4, 3, 2, 4]
_COLS18_SEM = ["BACKBONE (L0–L10)", "NECK · FPN 上向き (L11–L16)", "HEAD (L17)"]
_ROLES18_SEM = {
    "4": "P3 として L15 でも使う", "6": "P4 として L12 でも使う",
    "13": "補助出力（40×40）として SemanticSegment へ", "16": "主出力（80×80）として SemanticSegment へ",
}

_COL29_RTDETR = [0]*10 + [1]*12 + [2]*6 + [3]
_ROW29_RTDETR = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9,              # L0-L9: HGNetv2 Backbone
    11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,      # L10-L21: AIFI + FPN 上向き
    1, 4, 5, 7, 9, 10,                          # L22-L27: PAN 下向き
    5,                                          # L28: RTDETRDecoder
]
_COLS29_RTDETR = ["BACKBONE · HGNetv2 (L0–L9)", "ENCODER · AIFI + FPN (L10–L21)", "NECK · PAN 下向き (L22–L27)", "DECODER (L28)"]
_ROLES29_RTDETR = {
    "3": "P3 (80×80) として L19 でも使う", "7": "P4 (40×40) として L14 でも使う",
    "12": "FPN P5 として L26 でも使う", "17": "FPN P4 として L23 でも使う",
    "21": "P3/8 (80×80) 特徴として RTDETRDecoder へ", "24": "P4/16 (40×40) 特徴として RTDETRDecoder へ", "27": "P5/32 (20×20) 特徴として RTDETRDecoder へ",
}

MODELS = {
    "yolo11": dict(
        id="yolo11", title="YOLO11n", task="detect", weights="yolo11n.pt", out_html="yolo11_viz.html", data_dir="data/yolo11",
        can_infer=True, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2 · 出力 P5", "Detect"],
    ),
    "yolo11_seg": dict(
        id="yolo11_seg", title="YOLO11n-seg", task="seg", weights="yolo11n-seg.pt", out_html="yolo11_seg_viz.html", data_dir="data/yolo11_seg",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2 · 出力 P5", "Segment Head"],
    ),
    "yolo11_pose": dict(
        id="yolo11_pose", title="YOLO11n-pose", task="pose", weights="yolo11n-pose.pt", out_html="yolo11_pose_viz.html", data_dir="data/yolo11_pose",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2 · 出力 P5", "Pose Head"],
    ),
    "yolo12": dict(
        id="yolo12", title="YOLO12n", task="detect", weights="yolo12n.pt", out_html="yolo12_viz.html", data_dir="data/yolo12",
        can_infer=False, attn_layer=8, col_of=_COL22, row_of=_ROW22, cols=_COLS22, roles=_ROLES22,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "A2C2f · P4",
               "Conv · P5/32", "A2C2f · P5", "Upsample ×2", "Concat (+P4)", "A2C2f · N4",
               "Upsample ×2", "Concat (+P3)", "A2C2f · 出力 P3", "Conv s2", "Concat (+N4)", "A2C2f · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2 · 出力 P5", "Detect"],
    ),
    "yolo26": dict(
        id="yolo26", title="YOLO26n", task="detect", weights="yolo26n.pt", out_html="yolo26_viz.html", data_dir="data/yolo26",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2+PSA · P5", "Detect (DFLなし)"],
    ),
    "yolo26_seg": dict(
        id="yolo26_seg", title="YOLO26n-seg", task="seg", weights="yolo26n-seg.pt", out_html="yolo26_seg_viz.html", data_dir="data/yolo26_seg",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2+PSA · P5", "Segment26 Head"],
    ),
    "yolo26_pose": dict(
        id="yolo26_pose", title="YOLO26n-pose", task="pose", weights="yolo26n-pose.pt", out_html="yolo26_pose_viz.html", data_dir="data/yolo26_pose",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2+PSA · P5", "Pose26 Head"],
    ),
    "yolo26_depth": dict(
        id="yolo26_depth", title="YOLO26n-depth", task="depth", weights="yolo26n-depth.pt", out_html="yolo26_depth_viz.html", data_dir="data/yolo26_depth",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles={
            "4": "P3 として L15 でも使う", "6": "P4 として L12 でも使う", "10": "P5 として L21 でも使う", "13": "N4 として L18 でも使う",
            "16": "80×80 特徴として Depth Head へ", "19": "40×40 特徴として Depth Head へ", "22": "20×20 特徴として Depth Head へ",
        },
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2+PSA · P5", "Depth Head"],
    ),
    "yolo26_sem": dict(
        id="yolo26_sem", title="YOLO26n-sem", task="sem", weights="yolo26n-sem.pt", out_html="yolo26_sem_viz.html", data_dir="data/yolo26_sem",
        can_infer=False, attn_layer=10, col_of=_COL18_SEM, row_of=_ROW18_SEM, cols=_COLS18_SEM, roles=_ROLES18_SEM,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "SemanticSegment"],
    ),
    "yolov8_cls": dict(
        id="yolov8_cls", title="YOLOv8n-cls", task="classify", imgsz=224, weights="yolov8n-cls.pt", out_html="yolov8_cls_viz.html", data_dir="data/yolov8_cls",
        can_infer=False, attn_layer=None, col_of=_COL10_CLS, row_of=_ROW10_CLS, cols=_COLS10_CLS, roles=_ROLES10_CLS,
        names=["Conv · P1/2", "Conv · P2/4", "C2f", "Conv · P3/8", "C2f · P3", "Conv · P4/16", "C2f · P4",
               "Conv · P5/32", "C2f · P5", "Classify"],
    ),
    "rtdetr_l": dict(
        id="rtdetr_l", title="RT-DETR-L", task="rtdetr", loader="rtdetr", weights="rtdetr-l.pt", out_html="rtdetr_l_viz.html", data_dir="data/rtdetr_l",
        can_infer=False, attn_layer=11, col_of=_COL29_RTDETR, row_of=_ROW29_RTDETR, cols=_COLS29_RTDETR, roles=_ROLES29_RTDETR,
        names=["HGStem · P2/4", "HGBlock", "DWConv · P3/8", "HGBlock · P3", "DWConv · P4/16", "HGBlock", "HGBlock", "HGBlock · P4",
               "DWConv · P5/32", "HGBlock · P5", "Conv 1×1", "AIFI · Self-Attn", "Conv 1×1 · FPN P5", "Upsample ×2",
               "Conv 1×1 (P4)", "Concat (+P4)", "RepC3", "Conv 1×1 · FPN P4", "Upsample ×2", "Conv 1×1 (P3)",
               "Concat (+P3)", "RepC3 · 出力 P3", "Conv s2", "Concat (+FPN P4)", "RepC3 · 出力 P4", "Conv s2",
               "Concat (+FPN P5)", "RepC3 · 出力 P5", "RTDETRDecoder"],
    ),
    "yolov8": dict(
        id="yolov8", title="YOLOv8n", task="detect", weights="yolov8n.pt", out_html="yolov8_viz.html", data_dir="data/yolov8",
        can_infer=False, attn_layer=None, col_of=_COL23, row_of=_ROW23, cols=_COLS23, roles=_ROLES23,
        names=["Conv · P1/2", "Conv · P2/4", "C2f", "Conv · P3/8", "C2f · P3", "Conv · P4/16", "C2f · P4",
               "Conv · P5/32", "C2f", "SPPF · P5", "Upsample ×2", "Concat (+P4)", "C2f · N4",
               "Upsample ×2", "Concat (+P3)", "C2f · 出力 P3", "Conv s2", "Concat (+N4)", "C2f · 出力 P4",
               "Conv s2", "Concat (+P5)", "C2f · 出力 P5", "Detect"],
    ),
    "yolov8_seg": dict(
        id="yolov8_seg", title="YOLOv8n-seg", task="seg", weights="yolov8n-seg.pt", out_html="yolov8_seg_viz.html", data_dir="data/yolov8_seg",
        can_infer=False, attn_layer=None, col_of=_COL23, row_of=_ROW23, cols=_COLS23, roles=_ROLES23,
        names=["Conv · P1/2", "Conv · P2/4", "C2f", "Conv · P3/8", "C2f · P3", "Conv · P4/16", "C2f · P4",
               "Conv · P5/32", "C2f", "SPPF · P5", "Upsample ×2", "Concat (+P4)", "C2f · N4",
               "Upsample ×2", "Concat (+P3)", "C2f · 出力 P3", "Conv s2", "Concat (+N4)", "C2f · 出力 P4",
               "Conv s2", "Concat (+P5)", "C2f · 出力 P5", "Segment Head"],
    ),
    "yolov8_pose": dict(
        id="yolov8_pose", title="YOLOv8n-pose", task="pose", weights="yolov8n-pose.pt", out_html="yolov8_pose_viz.html", data_dir="data/yolov8_pose",
        can_infer=False, attn_layer=None, col_of=_COL23, row_of=_ROW23, cols=_COLS23, roles=_ROLES23,
        names=["Conv · P1/2", "Conv · P2/4", "C2f", "Conv · P3/8", "C2f · P3", "Conv · P4/16", "C2f · P4",
               "Conv · P5/32", "C2f", "SPPF · P5", "Upsample ×2", "Concat (+P4)", "C2f · N4",
               "Upsample ×2", "Concat (+P3)", "C2f · 出力 P3", "Conv s2", "Concat (+N4)", "C2f · 出力 P4",
               "Conv s2", "Concat (+P5)", "C2f · 出力 P5", "Pose Head"],
    ),
    "yolov9": dict(
        id="yolov9", title="YOLOv9t", task="detect", weights="yolov9t.pt", out_html="yolov9_viz.html", data_dir="data/yolov9",
        can_infer=False, attn_layer=None, col_of=_COL23, row_of=_ROW23, cols=_COLS23, roles=_ROLES23,
        names=["Conv · P1/2", "Conv · P2/4", "ELAN1", "AConv · P3/8", "RepNCSPELAN4 · P3", "AConv · P4/16",
               "RepNCSPELAN4 · P4", "AConv · P5/32", "RepNCSPELAN4", "SPPELAN · P5", "Upsample ×2", "Concat (+P4)",
               "RepNCSPELAN4 · N4", "Upsample ×2", "Concat (+P3)", "RepNCSPELAN4 · P3", "AConv s2", "Concat (+N4)",
               "RepNCSPELAN4 · P4", "AConv s2", "Concat (+P5)", "RepNCSPELAN4 · P5", "Detect"],
    ),
    "yolov10": dict(
        id="yolov10", title="YOLOv10n", task="detect", weights="yolov10n.pt", out_html="yolov10_viz.html", data_dir="data/yolov10",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C2f", "Conv · P3/8", "C2f · P3", "SCDown · P4/16", "C2f · P4",
               "SCDown · P5/32", "C2f", "SPPF", "PSA · P5", "Upsample ×2", "Concat (+P4)", "C2f · N4",
               "Upsample ×2", "Concat (+P3)", "C2f · 出力 P3", "Conv s2", "Concat (+N4)", "C2f · 出力 P4",
               "SCDown s2", "Concat (+P5)", "C2fCIB · 出力 P5", "v10Detect"],
    ),
}


def resolve_weights(weights="yolo11n.pt"):
    """weights/ 配下に重みファイルがあればそちらを優先して返す。"""
    p = pathlib.Path(weights)
    if p.exists():
        return str(p)
    wp = WEIGHTS_DIR / p.name
    if wp.exists():
        return str(wp)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    return str(wp)


def load_model_and_sample(weights="yolo11n.pt", image_path=None, imgsz=640, loader=None):
    """YOLO / RT-DETR モデルと letterbox 済みサンプル画像テンソルを返す。"""
    cls = RTDETR if (loader == "rtdetr" or "rtdetr" in str(weights).lower()) else YOLO
    wrapper = cls(resolve_weights(weights))
    model = wrapper.model.float().eval()
    if getattr(wrapper, "names", None):
        model.names = wrapper.names
    p = pathlib.Path(image_path) if image_path else DEFAULT_IMAGE
    if not p.exists():
        p = pathlib.Path(os.path.dirname(ultralytics.__file__)) / "assets" / "bus.jpg"
    img0 = cv2.imread(str(p))
    if img0 is None:
        raise FileNotFoundError(f"画像を読み込めませんでした: {p}")
    img = LetterBox((imgsz, imgsz), auto=False)(image=img0)  # imgsz x imgsz BGR
    x = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1)[None].float() / 255
    return model, img0, img, x, p.name


def b64(buf, mime):
    return f"data:{mime};base64," + base64.b64encode(buf).decode()


def jpg(im, q=80):
    return b64(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes(), "image/jpeg")


def png_gray(a, maxside):
    a = np.asarray(a, np.float32)
    lo, hi = np.percentile(a, 1), np.percentile(a, 99.5)
    norm = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
    h, w = norm.shape
    if max(h, w) > maxside:
        norm = cv2.resize(norm, (maxside, maxside), interpolation=cv2.INTER_AREA)
    return b64(cv2.imencode(".png", (norm * 255).astype(np.uint8))[1].tobytes(), "image/png")


def png_cam(a, maxside, hi=None):
    a = np.asarray(a, np.float32)
    mx = float(a.max())
    if mx <= 1e-12:
        return None
    scale = float(hi) if hi is not None else max(float(np.percentile(a, 99.5)), mx * 0.35)
    norm = np.clip(a / (scale + 1e-8), 0, 1) ** 0.5
    h, w = norm.shape
    if max(h, w) > maxside:
        norm = cv2.resize(norm, (maxside, maxside), interpolation=cv2.INTER_AREA)
    return b64(cv2.imencode(".png", (norm * 255).astype(np.uint8))[1].tobytes(), "image/png")


def run_layers(model, x, retain_grad=False):
    """Head 手前（L0〜LN-2）までの順伝播を実行し、各層の出力リストを返す。"""
    ys, t = [], x
    for m in model.model[:-1]:
        if m.f == -1:
            inp = t
        elif isinstance(m.f, list):
            inp = [t if j == -1 else (ys[len(ys) + j] if j < 0 else ys[j]) for j in m.f]
        else:
            inp = ys[len(ys) + m.f] if m.f < 0 else ys[m.f]
        t = m(inp)
        if retain_grad:
            t.retain_grad()
        ys.append(t)
    return ys


def decode_detections(pred, names, nc=None, conf_thres=0.25, iou_thres=0.7, keep_extra=False):
    """モデル出力 (1, 4+nc+extra, 8400) から候補・NMS 後の箱・クラス別最大確信度順を返す。"""
    while isinstance(pred, (list, tuple)):
        pred = pred[0]
    raw = pred[0]
    nc = int(nc) if nc is not None else len(names)
    scores = raw[4:4 + nc]
    cmax, carg = scores.max(0)
    keep = (cmax > conf_thres).nonzero().flatten()
    cands = []
    for a in keep.tolist():
        cxw, cyw, w, h = raw[:4, a].tolist()
        cands.append(dict(
            xyxy=[round(cxw - w / 2, 1), round(cyw - h / 2, 1), round(cxw + w / 2, 1), round(cyw + h / 2, 1)],
            conf=round(float(cmax[a]), 3),
            cls=int(carg[a]),
        ))
    dets = non_max_suppression(pred, conf_thres=conf_thres, iou_thres=iou_thres, nc=nc)[0]
    boxes = []
    for d in dets:
        b = dict(
            xyxy=[round(float(v), 1) for v in d[:4]],
            conf=round(float(d[4]), 3),
            cls=int(d[5]),
            name=names[int(d[5])],
        )
        if keep_extra and len(d) > 6:
            b["_extra"] = d[6:].tolist()
        boxes.append(b)
    cls_max, _ = scores.max(1)
    det_cls = list(dict.fromkeys(b["cls"] for b in boxes))
    class_order = det_cls + [int(c) for c in torch.argsort(-cls_max).tolist() if int(c) not in det_cls]
    return pred, scores, cls_max, cands, boxes, class_order


def _r4(v):
    return float(f"{float(v):.4g}")


def tensor_stats(a):
    a = np.asarray(a, np.float32)
    h, e = np.histogram(a, 24)
    return dict(min=_r4(a.min()), max=_r4(a.max()), mean=_r4(a.mean()), std=_r4(a.std()),
                hist=h.tolist(), range=[_r4(e[0]), _r4(e[-1])])


def _pack_fn_tensor(t, max_mean=64, max_ch=48, same_as_stage=False):
    """関数単位の中間テンソル（(1, C, H, W) または (C, H, W)）を可視化データにまとめる。"""
    if same_as_stage:
        return dict(sameAsStage=True)
    a = t[0].detach().float().numpy() if t.ndim == 4 else t.detach().float().numpy()
    if a.ndim == 4:  # e.g. (4, 16, H, W) -> flatten leading dims
        a = a.reshape(-1, a.shape[-2], a.shape[-1])
    C, H, W = a.shape
    std = a.reshape(C, -1).std(1)
    top = np.argsort(-std)[:min(4, C)]
    return dict(
        mean=png_gray(np.abs(a).mean(0), min(H, max_mean)),
        ch=[dict(idx=int(c), img=png_gray(a[int(c)], min(H, max_ch))) for c in top],
        stats=tensor_stats(a),
    )


def _mod_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def _wshape(m):
    parts = []
    for k, p in m.named_parameters(recurse=False):
        parts.append(f"{k}:{tuple(p.shape)}")
    return ", ".join(parts)


def conv_stage_code(out_var, in_var, mod_expr, mod, padding=0, groups=1, comment=""):
    """Ultralytics Conv / DWConv のステージ代表コード文字列を生成する（BN 融合有無に自動追従）。"""
    extra = []
    if padding:
        extra.append(f"padding={padding}")
    if groups != 1:
        extra.append(f"groups={groups}")
    ex = (", " + ", ".join(extra)) if extra else ""
    cmt = f"  # {comment}" if comment else ""
    if hasattr(mod, "bn"):
        return f"{out_var} = F.silu(F.batch_norm(F.conv2d({in_var}, {mod_expr}.conv.weight{ex}), {mod_expr}.bn)){cmt}"
    bias = f", {mod_expr}.conv.bias" if mod.conv.bias is not None else ""
    return f"{out_var} = F.silu(F.conv2d({in_var}, {mod_expr}.conv.weight{bias}{ex})){cmt}"


def funcs_conv(mod, x_in, path, in_var="x"):
    """Ultralytics Conv / DWConv を PyTorch 関数ステップに分解して実測する（BN 融合時は F.conv2d → F.silu）。"""
    c = mod.conv
    has_bn = hasattr(mod, "bn")
    k = c.kernel_size[0]
    s = c.stride[0]
    p = c.padding[0]
    g = c.groups
    args = [in_var, f"{path}.conv.weight"]
    if c.bias is not None:
        args.append(f"{path}.conv.bias")
    if s != 1:
        args.append(f"stride={s}")
    if p != 0:
        args.append(f"padding={p}")
    if g != 1:
        args.append(f"groups={g}")
    conv_kind = f"DWConv {k}×{k}" if g > 1 else f"Conv {k}×{k}"

    if not has_bn:
        with torch.no_grad():
            y0 = c(x_in)
            y1 = mod.act(y0.clone())  # inplace=True で y0 を上書きしないよう clone()
        return [
            dict(
                op="F.conv2d", label=f"F.conv2d ({k}×{k}{' dw' if g > 1 else ''})", fam="conv",
                path=f"{path}.conv", mod=repr(c), weights=_wshape(c),
                inShape=list(x_in.shape), outShape=list(y0.shape), params=_mod_params(c),
                code=f"y0 = F.conv2d({', '.join(args)})",
                desc=f"{conv_kind} 畳み込み（推論用に学習時の BatchNorm を重み・バイアスへ融合済み）。SiLU 活性化前の出力。",
                **_pack_fn_tensor(y0),
            ),
            dict(
                op="F.silu", label="F.silu", fam="ff",
                path=f"{path}.act", mod="SiLU()", weights="",
                inShape=list(y0.shape), outShape=list(y1.shape), params=0,
                code="y1 = F.silu(y0)  # y0 * torch.sigmoid(y0)",
                desc="SiLU（Swish）活性化関数。負の領域を滑らかに 0 付近（最小 -0.278）へ押しつぶし、正の反応を通す。",
                **_pack_fn_tensor(y1, same_as_stage=True),
            ),
        ]

    with torch.no_grad():
        y0 = c(x_in)
        y1 = mod.bn(y0)
        y2 = mod.act(y1.clone())  # inplace=True で y1 を上書きしないよう clone()
    return [
        dict(
            op="F.conv2d", label=f"F.conv2d ({k}×{k}{' dw' if g > 1 else ''})", fam="conv",
            path=f"{path}.conv", mod=repr(c), weights=_wshape(c),
            inShape=list(x_in.shape), outShape=list(y0.shape), params=_mod_params(c),
            code=f"y0 = F.conv2d({', '.join(args)})",
            desc=f"{conv_kind} 畳み込み（bias=False）。まだ BatchNorm や活性化を通っていない生の内積出力。",
            **_pack_fn_tensor(y0),
        ),
        dict(
            op="F.batch_norm", label="F.batch_norm", fam="structure",
            path=f"{path}.bn", mod=f"BatchNorm2d({mod.bn.num_features}, eps={mod.bn.eps})", weights=_wshape(mod.bn),
            inShape=list(y0.shape), outShape=list(y1.shape), params=_mod_params(mod.bn),
            code=f"y1 = F.batch_norm(y0, {path}.bn.running_mean, {path}.bn.running_var, weight, bias, eps={mod.bn.eps})",
            desc="チャンネルごとの平均・分散で正規化し、学習済みの γ (weight) と β (bias) でスケール・シフトする。負の値も含む。",
            **_pack_fn_tensor(y1),
        ),
        dict(
            op="F.silu", label="F.silu", fam="ff",
            path=f"{path}.act", mod="SiLU()", weights="",
            inShape=list(y1.shape), outShape=list(y2.shape), params=0,
            code="y2 = F.silu(y1)  # y1 * torch.sigmoid(y1)",
            desc="SiLU（Swish）活性化関数。負の領域を滑らかに 0 付近（最小 -0.278）へ押しつぶし、正の反応を通す。",
            **_pack_fn_tensor(y2, same_as_stage=True),
        ),
    ]


def funcs_conv2d(mod, x_in, path, in_var="x", desc_extra=""):
    """単体の nn.Conv2d（BN・SiLU なし）を F.conv2d として記録する。"""
    with torch.no_grad():
        y = mod(x_in)
    k = mod.kernel_size[0]
    return [dict(
        op="F.conv2d", label=f"F.conv2d ({k}×{k}, bias)", fam="conv",
        path=path, mod=repr(mod), weights=_wshape(mod),
        inShape=list(x_in.shape), outShape=list(y.shape), params=_mod_params(mod),
        code=f"y = F.conv2d({in_var}, {path}.weight, {path}.bias)",
        desc=f"最終射影の {k}×{k} 畳み込み（bias=True、BatchNorm・SiLU なし）。{desc_extra}",
        **_pack_fn_tensor(y, same_as_stage=True),
    )]


def funcs_convt(mod, x_in, path, in_var="x"):
    """nn.ConvTranspose2d を F.conv_transpose2d として記録する。"""
    with torch.no_grad():
        y = mod(x_in)
    k, s = mod.kernel_size[0], mod.stride[0]
    return [dict(
        op="F.conv_transpose2d", label=f"F.conv_transpose2d ({k}×{k} s{s})", fam="conv",
        path=path, mod=repr(mod), weights=_wshape(mod),
        inShape=list(x_in.shape), outShape=list(y.shape), params=_mod_params(mod),
        code=f"y = F.conv_transpose2d({in_var}, {path}.weight, {path}.bias, stride={s})",
        desc=f"学習可能な転置畳み込みで縦横を {s} 倍（{x_in.shape[2]}×{x_in.shape[3]} → {y.shape[2]}×{y.shape[3]}）に拡大する。",
        **_pack_fn_tensor(y, same_as_stage=True),
    )]


def funcs_direct_box(b2, stride, head_idx=23):
    """YOLO26 (reg_max=1, DFL なし) の直接 4 辺距離 → dist2bbox デコードを関数レベルに分解する。"""
    with torch.no_grad():
        B, C, H, W = b2.shape
        lt, rb = b2.chunk(2, dim=1)  # (1, 2, H, W) each
        gy, gx = torch.meshgrid(torch.arange(H, dtype=torch.float32) + 0.5, torch.arange(W, dtype=torch.float32) + 0.5, indexing="ij")
        anc = torch.stack([gx, gy], dim=0).unsqueeze(0)  # (1, 2, H, W)
        x1y1 = anc - lt
        x2y2 = anc + rb
        wh = (x2y2 - x1y1) * float(stride)
    return [
        dict(
            op="nn.Identity", label="DFL なし (Identity)", fam="structure",
            path=f"model.{head_idx}.dfl", mod="Identity()  # reg_max=1", weights="",
            inShape=list(b2.shape), outShape=list(b2.shape), params=0,
            code="dist = b2  # DFL (softmax 16 ビン) を使わず 4ch (l,t,r,b) をそのまま距離として使う",
            desc="YOLO26 では DFL を廃止し、cv2.2 の 4 チャンネル出力をそのままアンカー中心からの 4 辺距離（左・上・右・下）として扱う。",
            **_pack_fn_tensor(b2),
        ),
        dict(
            op="Tensor.chunk / sub / add", label="anchor ∓ (l,t,r,b) × s", fam="router",
            path=f"model.{head_idx} (dist2bbox)", mod=f"dist2bbox(stride={stride})", weights=f"anchors:(2, {H*W})",
            inShape=list(b2.shape), outShape=list(b2.shape), params=0,
            code=f"x1y1 = anchor - lt; x2y2 = anchor + rb; xywh = cat((x1y1+x2y2)/2, x2y2-x1y1) * {stride}",
            desc=f"各マス中心座標から (左, 上) を引き、(右, 下) を足して stride={stride} 倍することで 640×640 画像上のバウンディングボックスを得る。",
            mean=png_gray(wh[0].mean(0).numpy(), min(H, 64)),
            ch=[dict(idx=k, img=png_gray(wh[0, k].numpy(), min(H, 48))) for k in range(2)],
            stats=tensor_stats(wh.numpy()),
        ),
    ]


def funcs_dfl(b2, dfl_mod, stride, head_idx=23):
    """DFL（64ch → 4辺距離）を Tensor.view → Tensor.softmax → F.conv2d(固定重み 0..15) に分解する。"""
    with torch.no_grad():
        B, C, H, W = b2.shape
        y0 = b2.view(B, 4, 16, H, W)
        y1 = y0.softmax(dim=2)
        bins = torch.arange(16, dtype=torch.float32).view(1, 1, 16, 1, 1)
        y2 = (y1 * bins).sum(dim=2)
        prob_peak = y1[0].max(dim=1).values  # (4, H, W) 各辺分布のピーク鋭さ
    return [
        dict(
            op="Tensor.view", label="Tensor.view (4×16)", fam="structure",
            path=f"model.{head_idx}.dfl", mod="view(1, 4, 16, H, W)", weights="",
            inShape=list(b2.shape), outShape=list(y0.shape), params=0,
            code=f"y0 = b2.view(1, 4, 16, {H}, {W})  # 4 辺 × 16 段階ビン",
            desc="64 チャンネルを「左・上・右・下の 4 辺 × 0〜15 の 16 ビン」の 5 次元テンソルに並べ替える（値そのものは不変）。",
            **_pack_fn_tensor(b2),
        ),
        dict(
            op="Tensor.softmax", label="Tensor.softmax (dim=2)", fam="attention",
            path=f"model.{head_idx}.dfl", mod="softmax(dim=2)", weights="",
            inShape=list(y0.shape), outShape=list(y1.shape), params=0,
            code="y1 = y0.softmax(dim=2)  # 16 ビンの確率分布 (合計=1)",
            desc="各辺の 16 ビンを確率分布に変換する。マップは各辺分布の最大確率（ピークが鋭く確信が高いほど明るい）。",
            mean=png_gray(prob_peak.mean(0).numpy(), min(H, 64)),
            ch=[dict(idx=k, img=png_gray(prob_peak[k].numpy(), min(H, 48))) for k in range(4)],
            stats=tensor_stats(y1.numpy()),
        ),
        dict(
            op="F.conv2d", label="F.conv2d (固定重み 0..15)", fam="router",
            path=f"model.{head_idx}.dfl.conv", mod=repr(dfl_mod.conv), weights="weight:(1, 16, 1, 1) [0..15 固定]",
            inShape=list(y1.shape), outShape=list(y2.shape), params=_mod_params(dfl_mod),
            code=f"dist = F.conv2d(y1.transpose(1,2), weight=[0..15])  # ×{stride} で px",
            desc=f"固定重み [0, 1, …, 15] との内積で各辺の期待値（マス単位の距離）を求める。stride={stride} 倍するとピクセル距離になる。",
            **_pack_fn_tensor(y2, same_as_stage=True),
        ),
    ]


def funcs_sigmoid(logits, nc, head_idx=23):
    """Class 枝の torch.sigmoid を関数レベルで記録する。"""
    with torch.no_grad():
        y = logits.sigmoid()
    return [dict(
        op="torch.sigmoid", label=f"torch.sigmoid ({nc}ch)", fam="output",
        path=f"model.{head_idx} (post)", mod="torch.sigmoid", weights="",
        inShape=list(logits.shape), outShape=list(y.shape), params=0,
        code="probs = torch.sigmoid(logits)  # 1 / (1 + exp(-x))",
        desc=f"{nc} クラスそれぞれの生ロジットを独立に 0〜1 の確信度に変換する（多ラベル対応のため softmax ではなく sigmoid）。",
        **_pack_fn_tensor(y, same_as_stage=True),
    )]


def funcs_kpts_decode(k2, stride, head_idx=23, direct_offset=False):
    """Pose Head の kpts_decode (51ch → 17×(x,y,vis)) を PyTorch 関数レベルに分解して実測する。"""
    with torch.no_grad():
        B, C, H, W = k2.shape
        y0 = k2.view(B, 17, 3, H, W)
        gy, gx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
        if direct_offset:
            anc = torch.stack([gx + 0.5, gy + 0.5], dim=0).view(1, 1, 2, H, W)
            xy_grid = y0[:, :, :2] + anc
            xy_norm = torch.sqrt(y0[0, :, 0] ** 2 + y0[0, :, 1] ** 2)
            off_op, off_lbl, off_mod = "Tensor.add", "xy + anchor (Pose26)", "add(anchors)"
            off_code = "xy_grid = y0[:, :, :2] + anchors  # Pose26 直接オフセット"
            off_desc = "YOLO26 Pose26 は (dx, dy) を 2 倍せず直接アンカー中心座標に足してグリッド座標を得る（マップはオフセット距離の大きさ）。"
        else:
            anc = torch.stack([gx, gy], dim=0).view(1, 1, 2, H, W)
            xy_grid = y0[:, :, :2] * 2.0 + anc
            xy_norm = torch.sqrt((y0[0, :, 0] * 2.0) ** 2 + (y0[0, :, 1] * 2.0) ** 2)
            off_op, off_lbl, off_mod = "Tensor.mul / add", "xy*2 + anchor - 0.5", "mul(2.0) + (anchors - 0.5)"
            off_code = "xy_grid = y0[:, :, :2] * 2.0 + (anchors - 0.5)"
            off_desc = "予測オフセット (dx, dy) を 2 倍して各アンカー座標に足し、グリッド上の関節座標に変換する（マップはオフセット距離の大きさ）。"
        xy_px = xy_grid * float(stride)
        vis = y0[:, :, 2].sigmoid()
    return [
        dict(
            op="Tensor.view", label="Tensor.view (17×3)", fam="structure",
            path=f"model.{head_idx}.kpts_decode", mod=f"view(1, 17, 3, {H}, {W})", weights="",
            inShape=list(k2.shape), outShape=list(y0.shape), params=0,
            code=f"y0 = k2.view(1, 17, 3, {H}, {W})  # 17 関節 × (dx, dy, vis_logit)",
            desc="51 チャンネルを COCO 17 関節 × 3 成分（x オフセット, y オフセット, 可視ロジット）に構造化する。",
            **_pack_fn_tensor(k2),
        ),
        dict(
            op=off_op, label=off_lbl, fam="ff",
            path=f"model.{head_idx}.kpts_decode", mod=off_mod, weights=f"anchors:(2, {H*W})",
            inShape=[B, 17, 2, H, W], outShape=list(xy_grid.shape), params=0,
            code=off_code, desc=off_desc,
            mean=png_gray(xy_norm.mean(0).numpy(), min(H, 64)),
            ch=[dict(idx=k, img=png_gray(xy_norm[k].numpy(), min(H, 48))) for k in [0, 5, 7, 9]],
            stats=tensor_stats(xy_grid.numpy()),
        ),
        dict(
            op="Tensor.mul", label=f"xy * stride ({stride})", fam="ff",
            path=f"model.{head_idx}.kpts_decode", mod=f"mul({stride})", weights=f"strides:(1, {H*W})",
            inShape=list(xy_grid.shape), outShape=list(xy_px.shape), params=0,
            code=f"xy_px = xy_grid * {stride}  # 640×640 画像座標へ変換",
            desc=f"グリッド座標を stride={stride} 倍して 640×640 入力画像上のピクセル座標 (x, y) を得る。",
            mean=png_gray(xy_px[0, :, 0].mean(0).numpy(), min(H, 64)),
            ch=[dict(idx=k, img=png_gray(xy_px[0, k, 0].numpy(), min(H, 48))) for k in [0, 5, 7, 9]],
            stats=tensor_stats(xy_px.numpy()),
        ),
        dict(
            op="torch.sigmoid", label="torch.sigmoid (可視)", fam="output",
            path=f"model.{head_idx}.kpts_decode", mod="torch.sigmoid", weights="",
            inShape=[B, 17, H, W], outShape=list(vis.shape), params=0,
            code="vis = torch.sigmoid(y0[:, :, 2])  # 17 関節の可視確信度 (0〜1)",
            desc="17 関節それぞれの可視性ロジットに Sigmoid を掛けて 0〜1 の信頼度に変換する（0.25 以上で骨格を描画）。",
            **_pack_fn_tensor(vis, same_as_stage=True),
        ),
    ]
