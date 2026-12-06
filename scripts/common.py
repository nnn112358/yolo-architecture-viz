"""YOLO11n データ抽出スクリプト群の共通ヘルパー。"""
import base64, os, pathlib
import cv2, numpy as np, torch
import ultralytics
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    from ultralytics.utils.ops import non_max_suppression

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = REPO_ROOT / "test.jpg"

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

MODELS = {
    "yolo11": dict(
        id="yolo11", title="YOLO11n", task="detect", weights="yolo11n.pt", out_html="yolo11_viz.html", data_dir="data",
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
    "yolo26": dict(
        id="yolo26", title="YOLO26n", task="detect", weights="yolo26n.pt", out_html="yolo26_viz.html", data_dir="data/yolo26",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2+PSA · P5", "Detect (DFLなし)"],
    ),
    "yolov8": dict(
        id="yolov8", title="YOLOv8n", task="detect", weights="yolov8n.pt", out_html="yolov8_viz.html", data_dir="data/yolov8",
        can_infer=False, attn_layer=None, col_of=_COL23, row_of=_ROW23, cols=_COLS23, roles=_ROLES23,
        names=["Conv · P1/2", "Conv · P2/4", "C2f", "Conv · P3/8", "C2f · P3", "Conv · P4/16", "C2f · P4",
               "Conv · P5/32", "C2f", "SPPF · P5", "Upsample ×2", "Concat (+P4)", "C2f · N4",
               "Upsample ×2", "Concat (+P3)", "C2f · 出力 P3", "Conv s2", "Concat (+N4)", "C2f · 出力 P4",
               "Conv s2", "Concat (+P5)", "C2f · 出力 P5", "Detect"],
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


def load_model_and_sample(weights="yolo11n.pt", image_path=None):
    """YOLO モデルと letterbox 済みサンプル画像テンソルを返す。"""
    model = YOLO(weights).model.float().eval()
    p = pathlib.Path(image_path) if image_path else DEFAULT_IMAGE
    if not p.exists():
        p = pathlib.Path(os.path.dirname(ultralytics.__file__)) / "assets" / "bus.jpg"
    img0 = cv2.imread(str(p))
    if img0 is None:
        raise FileNotFoundError(f"画像を読み込めませんでした: {p}")
    img = LetterBox((640, 640), auto=False)(image=img0)  # 640x640 BGR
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
    """Detect 手前（L0〜L22）までの順伝播を実行し、各層の出力リストを返す。"""
    ys, t = [], x
    for m in model.model[:-1]:
        inp = t if m.f == -1 else ([t if j == -1 else ys[j] for j in m.f] if isinstance(m.f, list) else ys[m.f])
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
