"""YOLO モデル（yolo11 / yolo26 / yolov8 / yolov9 / yolov10）を test.jpg で実行し、可視化データを書き出す。

使い方:
  python scripts/extract.py                  # yolo11 → data/data.json
  python scripts/extract.py --model yolov8   # yolov8 → data/yolov8/data.json
"""
import argparse, json, pathlib, sys
import cv2, numpy as np, torch, ultralytics

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import MODELS, REPO_ROOT, b64, decode_detections, jpg, load_model_and_sample, png_cam, png_gray, run_layers

COCO_KPTS = [
    "鼻", "左目", "右目", "左耳", "右耳", "左肩", "右肩", "左肘", "右肘",
    "左手首", "右手首", "左腰", "右腰", "左膝", "右膝", "左足首", "右足首",
]
COCO_SKELETON = [
    [0, 1], [0, 2], [1, 3], [2, 4], [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
    [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
]

ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default=None)
ap.add_argument("--model", choices=list(MODELS.keys()), default="yolo11")
args = ap.parse_args()

cfg = MODELS[args.model]
OUT = pathlib.Path(args.out) if args.out else (REPO_ROOT / cfg["data_dir"] / "data.json")
OUT.parent.mkdir(parents=True, exist_ok=True)

model, img0, img, x, src_name = load_model_and_sample(cfg["weights"])
names = model.names
det = model.model[-1]
task = cfg.get("task", "detect")
nc = int(det.nc)
n_layers = len(model.model)
head_idx = n_layers - 1
attn_layer = cfg["attn_layer"]

# 注意重み（C2PSA / PSA / A2C2f がある場合のみ対象層から捕まえる）
attn_store = {}
def attn_hook(mod, inp, out):
    t = inp[0]; B, C, H, W = t.shape; N_tok = H * W
    if type(mod).__name__ == "AAttn":
        qkv = mod.qkv(t).flatten(2).transpose(1, 2)
        q, k, v = (
            qkv.view(B, N_tok, mod.num_heads, mod.head_dim * 3)
            .permute(0, 2, 3, 1)
            .split([mod.head_dim, mod.head_dim, mod.head_dim], dim=2)
        )
        attn_store["attn"] = ((q * (mod.head_dim ** -0.5)).transpose(-2, -1) @ k).softmax(-1)[0].detach()
    else:
        qkv = mod.qkv(t)
        q, k, v = qkv.view(B, mod.num_heads, mod.key_dim * 2 + mod.head_dim, N_tok).split(
            [mod.key_dim, mod.key_dim, mod.head_dim], dim=2
        )
        attn_store["attn"] = ((q * mod.scale).transpose(-2, -1) @ k).softmax(-1)[0].detach()
    attn_store["hw"] = (H, W)

attn_hooks = []
if attn_layer is not None:
    for mm in model.model[attn_layer].modules():
        if type(mm).__name__ in ("Attention", "AAttn"):
            attn_hooks.append(mm.register_forward_hook(attn_hook))
            break

layers = []
with torch.no_grad():
    ys = run_layers(model, x)
    for m, t in zip(model.model[:-1], ys):
        a = t[0].numpy(); C, H, W = a.shape
        std = a.reshape(C, -1).std(1); top = np.argsort(-std)[:8]
        ch_pool = {str(int(c)): png_gray(a[int(c)], min(H, 80)) for c in top}
        layers.append(dict(
            i=m.i, f=m.f, type=m.type.split(".")[-1], C=C, H=H, W=W,
            params=int(sum(p.numel() for p in m.parameters())),
            mean=png_gray(np.abs(a).mean(0), min(H, 128)),
            ch=[dict(idx=int(c)) for c in top], chPool=ch_pool,
        ))
    feats = [ys[j] for j in det.f]
    levels = []
    for li, f in enumerate(feats):
        box = det.cv2[li](f)[0]; cls = det.cv3[li](f)[0]
        sc = cls.sigmoid(); mx, _ = sc.max(0)
        levels.append(dict(
            stride=int(det.stride[li]), H=f.shape[2], W=f.shape[3], C=f.shape[1],
            heat=png_gray(mx.numpy() ** 0.5, f.shape[2]), maxscore=float(mx.max()),
            _box=box, _sc=sc,
        ))
    raw_out = model(x)
    proto_t = raw_out[0][1] if isinstance(raw_out[0], tuple) and len(raw_out[0]) > 1 else None
    pred, scores, cls_max, cands, boxes, class_order = decode_detections(raw_out, names, nc=nc, keep_extra=(task != "detect"))

    seg_data = None
    pose_data = None
    if task == "seg" and proto_t is not None:
        proto_np = proto_t[0].numpy()  # (32, 160, 160)
        nm, PH, PW = proto_np.shape
        for b in boxes:
            mc = np.asarray(b.pop("_extra"), np.float32)
            logits = np.tensordot(mc, proto_np, axes=([0], [0]))  # (160, 160)
            prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
            x1, y1, x2, y2 = [v * PW / 640.0 for v in b["xyxy"]]
            yy, xx = np.ogrid[:PH, :PW]
            crop = (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)
            mask_u8 = ((prob > 0.5) & crop).astype(np.uint8) * 255
            b["mask"] = b64(cv2.imencode(".png", mask_u8)[1].tobytes(), "image/png")
            b["mc"] = [round(float(v), 3) for v in mc]
        seg_data = dict(
            nm=nm, H=PH, W=PW,
            protos=[dict(idx=k, img=png_gray(proto_np[k], 64)) for k in range(nm)],
        )
    elif task == "pose":
        nk_pts, nk_dim = int(det.kpt_shape[0]), int(det.kpt_shape[1])
        for b in boxes:
            ex = np.asarray(b.pop("_extra"), np.float32).reshape(nk_pts, nk_dim)
            b["kpts"] = [[round(float(p[0]), 1), round(float(p[1]), 1), round(float(p[2]), 3)] for p in ex]
        pose_data = dict(kptShape=[nk_pts, nk_dim], kptNames=COCO_KPTS[:nk_pts], skeleton=COCO_SKELETON)

for h in attn_hooks:
    h.remove()

offs = [0]
for l in levels:
    offs.append(offs[-1] + l["H"] * l["W"])

reg_max = int(getattr(det, "reg_max", 16))


def make_dfl(cls_i):
    anchor = int(torch.argmax(scores[cls_i]))
    lv = max(i for i in range(3) if anchor >= offs[i]); local = anchor - offs[lv]
    L = levels[lv]; gy, gx = divmod(local, L["W"])
    if reg_max > 1:
        dist = L["_box"][:, gy, gx].view(4, reg_max).softmax(1)
        probs = [[round(float(p), 4) for p in r] for r in dist]
        expect = [round(float((r * torch.arange(reg_max)).sum()), 3) for r in dist]
    else:
        probs = None
        expect = [round(float(v), 3) for v in L["_box"][:, gy, gx]]
    return dict(
        level=lv, stride=L["stride"], gx=gx, gy=gy, anchor=anchor, cls=names[cls_i],
        score=round(float(scores[cls_i, anchor]), 5), probs=probs, expect=expect,
    )


attn_pool = {} if "attn" in attn_store else None
A_attn = attn_store.get("attn")
AH, AW = attn_store.get("hw", (0, 0))


def make_attn(cls_i, dfl_info):
    if A_attn is None:
        return None
    cls_boxes = [b for b in boxes if b["cls"] == cls_i]
    if cls_boxes:
        cx = (cls_boxes[0]["xyxy"][0] + cls_boxes[0]["xyxy"][2]) / 2
        cy = (cls_boxes[0]["xyxy"][1] + cls_boxes[0]["xyxy"][3]) / 2
    else:
        cx = (dfl_info["gx"] + 0.5) * dfl_info["stride"]
        cy = (dfl_info["gy"] + 0.5) * dfl_info["stride"]
    qx = min(AW - 1, max(0, int(cx // 32)))
    qy = min(AH - 1, max(0, int(cy // 32)))
    key = f"{qx},{qy}"
    if key not in attn_pool:
        q = qy * AW + qx
        attn_pool[key] = [png_gray(A_attn[h, q].view(AH, AW).numpy() ** 0.5, AH) for h in range(A_attn.shape[0])]
    return dict(qname=names[cls_i], H=AH, W=AW, heads=A_attn.shape[0], qx=qx, qy=qy)


best_cls = boxes[0]["cls"] if boxes else class_order[0]
dfl = make_dfl(best_cls)
attn = make_attn(best_cls, dfl)

classes = {}
for rank, cid in enumerate(class_order):
    xg = x.clone().requires_grad_(True)
    gy_list = run_layers(model, xg, retain_grad=True)
    clss_g = [det.cv3[li](gy_list[j]) for li, j in enumerate(det.f)]
    all_logits = torch.cat([c.flatten(2) for c in clss_g], dim=2)[0]
    all_probs = all_logits.sigmoid()
    mask = all_probs[cid] > 0.25
    if mask.any():
        target = all_logits[cid][mask].sum()
        used_lv = [f"P{li + 3}/{levels[li]['stride']}" for li in range(3) if mask[offs[li]:offs[li + 1]].any()]
        target_info = f"確信度 0.25 以上の {int(mask.sum())} アンカー（{'・'.join(used_lv)}）のロジット合計から逆伝播"
    else:
        top_a = int(torch.argmax(all_logits[cid]))
        target = all_logits[cid, top_a]
        lv_top = max(i for i in range(3) if top_a >= offs[i])
        sc_top = float(all_probs[cid, top_a].detach())
        sc_txt = f"{sc_top:.4f}" if 0 < sc_top < 0.01 else f"{sc_top:.3f}"
        target_info = f"最大反応アンカー（P{lv_top + 3}/{levels[lv_top]['stride']}, 確信度 {sc_txt}）のロジットから逆伝播"
    target.backward()

    cam_side = 80 if rank < 10 else 48
    cls_layers = []
    for li, yt in enumerate(gy_list):
        A_t = yt[0].detach(); G_t = yt.grad[0].detach()
        prod = G_t * A_t
        hr = torch.relu(prod.sum(0)).numpy()
        imp = torch.relu(prod).sum(dim=(1, 2)).numpy()
        H = hr.shape[0]
        if float(imp.max()) > 1e-12:
            tot = float(imp.sum()) + 1e-12
            ch_list = []
            for c in np.argsort(-imp)[:8]:
                c = int(c)
                if float(imp[c]) <= 1e-12:
                    continue
                if rank < 10 and str(c) not in layers[li]["chPool"]:
                    layers[li]["chPool"][str(c)] = png_gray(A_t[c].numpy(), min(H, 80))
                ch_list.append(dict(idx=c, share=round(float(imp[c] / tot), 3)))
            cls_layers.append(dict(cam=png_cam(hr, min(H, cam_side)), active=True, ch=ch_list))
        else:
            cls_layers.append(dict(cam=None, active=False, ch=[]))

    cls_max_v = float(cls_max[cid])
    scale_hi = max(cls_max_v, 1e-5)
    cls_levels = [dict(
        stride=L["stride"], H=L["H"], W=L["W"], C=L["C"],
        heat=png_cam(L["_sc"][cid].numpy(), L["H"], hi=scale_hi),
        maxscore=float(L["_sc"][cid].max()),
    ) for L in levels]
    cls_dfl = make_dfl(cid)
    cls_attn = make_attn(cid, cls_dfl)
    classes[str(cid)] = dict(
        id=cid, name=names[cid], maxscore=round(cls_max_v, 5),
        count=sum(1 for b in boxes if b["cls"] == cid),
        method="hirescam", targetInfo=target_info,
        layers=cls_layers, levels=cls_levels, dfl=cls_dfl, attn=cls_attn,
    )

for l in levels:
    l.pop("_box"); l.pop("_sc")

meta = dict(
    id=cfg["id"], title=cfg["title"], task=task, nc=nc, weights=cfg["weights"],
    n=n_layers, headIdx=head_idx, regMax=reg_max,
    attnLayer=attn_layer if A_attn is not None else None,
    canInfer=cfg["can_infer"],
    cols=cfg["cols"], colOf=cfg["col_of"], rowOf=cfg["row_of"],
    names=cfg["names"], roles=cfg["roles"],
)

data = dict(
    meta=meta, sample=True, source=src_name, orig=[img0.shape[1], img0.shape[0]],
    version=ultralytics.__version__, total_params=int(sum(p.numel() for p in model.parameters())),
    image=jpg(img), names={int(k): v for k, v in names.items()},
    layers=layers, levels=levels, candidates=len(cands), cands=cands, boxes=boxes,
    dfl=dfl, attn=attn, attnPool=attn_pool, out_shape=list(pred.shape),
    seg=seg_data, pose=pose_data,
    classOrder=class_order, classes=classes,
)
json.dump(data, open(OUT, "w"), separators=(",", ":"))
print(cfg["title"], "->", OUT, OUT.stat().st_size // 1024, "KB", "cand", len(cands), "boxes", len(boxes), "classes", len(class_order))
