"""YOLO11n を bus.jpg で実際に動かし、可視化に使う中間データを data/data.json に書き出す。"""
import json, pathlib, sys
import numpy as np, torch, ultralytics

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import decode_detections, jpg, load_model_and_sample, png_cam, png_gray, run_layers

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "data/data.json")
OUT.parent.mkdir(parents=True, exist_ok=True)
model, img0, img, x, src_name = load_model_and_sample()
names = model.names

# C2PSA の注意重みを捕まえる
attn_store = {}
def attn_hook(mod, inp, out):
    t = inp[0]; B, C, H, W = t.shape; N = H * W
    qkv = mod.qkv(t)
    q, k, v = qkv.view(B, mod.num_heads, mod.key_dim * 2 + mod.head_dim, N).split([mod.key_dim, mod.key_dim, mod.head_dim], dim=2)
    attn_store["attn"] = ((q * mod.scale).transpose(-2, -1) @ k).softmax(-1)[0].detach()  # heads,N,N
    attn_store["hw"] = (H, W)
attn_hooks = [mm.register_forward_hook(attn_hook) for mm in model.modules() if type(mm).__name__ == "Attention"]

layers = []
with torch.no_grad():
    ys = run_layers(model, x)
    for m, t in zip(model.model[:-1], ys):
        a = t[0].numpy(); C, H, W = a.shape
        std = a.reshape(C, -1).std(1); top = np.argsort(-std)[:8]
        ch_pool = {str(int(c)): png_gray(a[int(c)], min(H, 80)) for c in top}
        layers.append(dict(i=m.i, f=m.f, type=m.type.split(".")[-1], C=C, H=H, W=W,
                           params=int(sum(p.numel() for p in m.parameters())),
                           mean=png_gray(np.abs(a).mean(0), min(H, 128)),
                           ch=[dict(idx=int(c)) for c in top], chPool=ch_pool))
    det = model.model[-1]
    feats = [ys[j] for j in det.f]
    levels = []
    for li, f in enumerate(feats):
        box = det.cv2[li](f)[0]; cls = det.cv3[li](f)[0]
        sc = cls.sigmoid(); mx, _ = sc.max(0)
        levels.append(dict(stride=int(det.stride[li]), H=f.shape[2], W=f.shape[3], C=f.shape[1],
                           heat=png_gray(mx.numpy() ** 0.5, f.shape[2]), maxscore=float(mx.max()),
                           _box=box, _sc=sc))
    pred, scores, cls_max, cands, boxes, class_order = decode_detections(model(x), names)

for h in attn_hooks: h.remove()
offs = [0]; [offs.append(offs[-1] + l["H"] * l["W"]) for l in levels]
A_attn = attn_store["attn"]; AH, AW = attn_store["hw"]
attn_pool = {}


def make_dfl(cls_i):
    anchor = int(torch.argmax(scores[cls_i]))
    lv = max(i for i in range(3) if anchor >= offs[i]); local = anchor - offs[lv]
    L = levels[lv]; gy, gx = divmod(local, L["W"])
    dist = L["_box"][:, gy, gx].view(4, 16).softmax(1)
    return dict(level=lv, stride=L["stride"], gx=gx, gy=gy, anchor=anchor, cls=names[cls_i],
                score=round(float(scores[cls_i, anchor]), 5),
                probs=[[round(float(p), 4) for p in r] for r in dist],
                expect=[round(float((r * torch.arange(16)).sum()), 3) for r in dist])


def make_attn(cls_i, dfl_info):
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


best = boxes[0]
dfl = make_dfl(best["cls"])
attn = make_attn(best["cls"], dfl)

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
                if float(imp[c]) <= 1e-12: continue
                if rank < 10 and str(c) not in layers[li]["chPool"]:
                    layers[li]["chPool"][str(c)] = png_gray(A_t[c].numpy(), min(H, 80))
                ch_list.append(dict(idx=c, share=round(float(imp[c] / tot), 3)))
            cls_layers.append(dict(cam=png_cam(hr, min(H, cam_side)), active=True, ch=ch_list))
        else:
            cls_layers.append(dict(cam=None, active=False, ch=[]))

    cls_max_v = float(cls_max[cid])
    scale_hi = max(cls_max_v, 1e-5)
    cls_levels = [dict(stride=L["stride"], H=L["H"], W=L["W"], C=L["C"],
                       heat=png_cam(L["_sc"][cid].numpy(), L["H"], hi=scale_hi), maxscore=float(L["_sc"][cid].max()))
                  for L in levels]
    cls_dfl = make_dfl(cid)
    cls_attn = make_attn(cid, cls_dfl)
    classes[str(cid)] = dict(
        id=cid, name=names[cid], maxscore=round(cls_max_v, 5),
        count=sum(1 for b in boxes if b["cls"] == cid),
        method="hirescam", targetInfo=target_info,
        layers=cls_layers, levels=cls_levels, dfl=cls_dfl, attn=cls_attn,
    )

for l in levels: l.pop("_box"); l.pop("_sc")

data = dict(
    sample=True, source=src_name, orig=[img0.shape[1], img0.shape[0]], version=ultralytics.__version__,
    total_params=int(sum(p.numel() for p in model.parameters())), image=jpg(img),
    names={int(k): v for k, v in names.items()}, layers=layers, levels=levels,
    candidates=len(cands), cands=cands, boxes=boxes, dfl=dfl, attn=attn, attnPool=attn_pool,
    out_shape=list(pred.shape), classOrder=class_order, classes=classes,
)
json.dump(data, open(OUT, "w"), separators=(",", ":"))
print(OUT, OUT.stat().st_size // 1024, "KB", "cand", len(cands), "boxes", len(boxes), "classes", len(class_order))
