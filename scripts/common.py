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


def decode_detections(pred, names, conf_thres=0.25, iou_thres=0.7):
    """モデル出力 (1, 84, 8400) から候補・NMS 後の箱・クラス別最大確信度順を返す。"""
    pred = pred[0] if isinstance(pred, (list, tuple)) else pred
    raw = pred[0]
    scores = raw[4:]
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
    dets = non_max_suppression(pred, conf_thres=conf_thres, iou_thres=iou_thres)[0]
    boxes = [dict(
        xyxy=[round(float(v), 1) for v in d[:4]],
        conf=round(float(d[4]), 3),
        cls=int(d[5]),
        name=names[int(d[5])],
    ) for d in dets]
    cls_max, _ = scores.max(1)
    det_cls = list(dict.fromkeys(b["cls"] for b in boxes))
    class_order = det_cls + [int(c) for c in torch.argsort(-cls_max).tolist() if int(c) not in det_cls]
    return pred, scores, cls_max, cands, boxes, class_order
