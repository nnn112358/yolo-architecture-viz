"""YOLO11n を bus.jpg で実際に動かし、可視化に使う中間データを data.json に書き出す。"""
import base64, io, json, os, sys
import cv2, numpy as np, torch
import ultralytics
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    from ultralytics.utils.ops import non_max_suppression

OUT = sys.argv[1] if len(sys.argv) > 1 else "data.json"
yolo = YOLO("yolo11n.pt")
model = yolo.model.float().eval()
names = model.names
img0 = cv2.imread(os.path.join(os.path.dirname(ultralytics.__file__), "assets", "bus.jpg"))
img = LetterBox((640, 640), auto=False)(image=img0)  # 640x640 BGR
def b64(buf, mime): return f"data:{mime};base64," + base64.b64encode(buf).decode()
def jpg(im, q=80): return b64(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes(), "image/jpeg")
def png_gray(a, maxside):
    a = np.asarray(a, np.float32); lo, hi = np.percentile(a, 1), np.percentile(a, 99.5)
    a = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
    h, w = a.shape
    if max(h, w) > maxside: a = cv2.resize(a, (maxside, maxside), interpolation=cv2.INTER_AREA)
    return b64(cv2.imencode(".png", (a * 255).astype(np.uint8))[1].tobytes(), "image/png")

x = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1)[None].float() / 255

# C2PSA の注意重みを捕まえる
attn_store = {}
def attn_hook(mod, inp, out):
    t = inp[0]; B, C, H, W = t.shape; N = H * W
    qkv = mod.qkv(t)
    q, k, v = qkv.view(B, mod.num_heads, mod.key_dim * 2 + mod.head_dim, N).split([mod.key_dim, mod.key_dim, mod.head_dim], dim=2)
    attn_store["attn"] = ((q * mod.scale).transpose(-2, -1) @ k).softmax(-1)[0]  # heads,N,N
    attn_store["hw"] = (H, W)
for mm in model.modules():
    if type(mm).__name__ == "Attention": mm.register_forward_hook(attn_hook)

layers, ys = [], []
with torch.no_grad():
    t = x
    for m in model.model[:-1]:
        inp = t if m.f == -1 else ([t if j == -1 else ys[j] for j in m.f] if isinstance(m.f, list) else ys[m.f])
        t = m(inp); ys.append(t)
        a = t[0].numpy(); C, H, W = a.shape
        std = a.reshape(C, -1).std(1); top = np.argsort(-std)[:8]
        side = min(H, 128)
        layers.append(dict(i=m.i, f=m.f, type=m.type.split(".")[-1], C=C, H=H, W=W,
                           params=int(sum(p.numel() for p in m.parameters())),
                           mean=png_gray(np.abs(a).mean(0), side),
                           ch=[dict(idx=int(c), img=png_gray(a[c], min(H, 96))) for c in top]))
    det = model.model[-1]
    feats = [ys[j] for j in det.f]
    levels = []
    for li, f in enumerate(feats):
        box = det.cv2[li](f)[0]; cls = det.cv3[li](f)[0]  # 64,H,W / 80,H,W
        sc = cls.sigmoid(); mx, am = sc.max(0)
        levels.append(dict(stride=int(det.stride[li]), H=f.shape[2], W=f.shape[3], C=f.shape[1],
                           heat=png_gray(mx.numpy() ** 0.5, f.shape[2]), maxscore=float(mx.max()),
                           _box=box, _sc=sc))
    pred = model(x)
    pred = pred[0] if isinstance(pred, (list, tuple)) else pred  # 1,84,8400
    raw = pred[0]
    cmax, carg = raw[4:].max(0)
    keep = (cmax > 0.25).nonzero().flatten()
    cand = int(keep.numel())
    cands = []
    for a in keep.tolist():
        cxw, cyw, w, h = raw[:4, a].tolist()
        cands.append(dict(xyxy=[round(cxw - w/2, 1), round(cyw - h/2, 1), round(cxw + w/2, 1), round(cyw + h/2, 1)], conf=round(float(cmax[a]), 3), cls=int(carg[a])))
    dets = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.7)[0]

boxes = [dict(xyxy=[round(float(v), 1) for v in d[:4]], conf=round(float(d[4]), 3), cls=int(d[5]), name=names[int(d[5])]) for d in dets]

# DFL の例: 最も確信度の高い検出に対応するアンカーを探す
best = boxes[0]
scores = raw[4:]
cls_i = best["cls"]
anchor = int(torch.argmax(scores[cls_i]))
offs = [0]; [offs.append(offs[-1] + l["H"] * l["W"]) for l in levels]
lv = max(i for i in range(3) if anchor >= offs[i]); local = anchor - offs[lv]
L = levels[lv]; gy, gx = divmod(local, L["W"])
dist = L["_box"][:, gy, gx].view(4, 16).softmax(1)
dfl = dict(level=lv, stride=L["stride"], gx=gx, gy=gy, anchor=anchor, cls=names[cls_i],
           score=round(float(scores[cls_i, anchor]), 3),
           probs=[[round(float(p), 4) for p in r] for r in dist],
           expect=[round(float((r * torch.arange(16)).sum()), 3) for r in dist])
for l in levels: l.pop("_box"); l.pop("_sc")

A = attn_store["attn"]; H, W = attn_store["hw"]
cx, cy = (best["xyxy"][0] + best["xyxy"][2]) / 2, (best["xyxy"][1] + best["xyxy"][3]) / 2
q = int(cy // 32) * W + int(cx // 32)
attn = dict(qname=best["name"], H=H, W=W, heads=A.shape[0], qx=int(cx // 32), qy=int(cy // 32),
            maps=[png_gray(A[h, q].view(H, W).numpy() ** 0.5, H) for h in range(A.shape[0])])

data = dict(sample=True, source="bus.jpg", orig=[img0.shape[1], img0.shape[0]], version=ultralytics.__version__, total_params=int(sum(p.numel() for p in model.parameters())),
            image=jpg(img), names={int(k): v for k, v in names.items()}, layers=layers, levels=levels,
            candidates=cand, cands=cands, boxes=boxes, dfl=dfl, attn=attn, out_shape=list(pred.shape))
json.dump(data, open(OUT, "w"))
print(OUT, os.path.getsize(OUT) // 1024, "KB", "cand", cand, "boxes", [(b["name"], b["conf"]) for b in boxes], "dfl", dfl["level"], dfl["expect"])
