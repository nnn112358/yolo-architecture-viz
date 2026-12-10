"""YOLO モデル（yolo11 / yolo26 / yolov8 / yolov9 / yolov10）を test.jpg で実行し、可視化データを書き出す。

使い方:
  python scripts/extract.py                  # yolo11 → data/data.json
  python scripts/extract.py --model yolov8   # yolov8 → data/yolov8/data.json
"""
import argparse, json, pathlib, sys
import cv2, numpy as np, torch, ultralytics

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import (
    MODELS, REPO_ROOT, _r4, b64, decode_detections, decode_obb_detections, jpg, load_model_and_sample,
    png_cam, png_gray, run_layers, tensor_stats,
)

CITYSCAPES_PALETTE = [
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153),
    (153, 153, 153), (250, 170, 30), (220, 220, 0), (107, 142, 35), (152, 251, 152),
    (70, 130, 180), (220, 20, 60), (255, 0, 0), (0, 0, 142), (0, 0, 70),
    (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32),
]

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

imgsz = cfg.get("imgsz", 640)
model, img0, img, x, src_name = load_model_and_sample(cfg["weights"], imgsz=imgsz, loader=cfg.get("loader"), in_ch=cfg.get("in_ch"))
in_ch = int(x.shape[1])
names = model.names if getattr(model, "names", None) else {0: "depth"}
det = model.model[-1]
task = cfg.get("task", "detect")
nc = int(getattr(det, "nc", len(names)))
n_layers = len(model.model)
head_idx = n_layers - 1
attn_layer = cfg["attn_layer"]
max_cam_classes = cfg.get("max_cam_classes")

# 注意重み（C2PSA / PSA / A2C2f / AIFI がある場合のみ対象層から捕まえる）
attn_store = {}
def attn_hook(mod, inp, out):
    t = inp[0]; B, C, H, W = t.shape; N_tok = H * W
    mname = type(mod).__name__
    if mname == "AAttn":
        qkv = mod.qkv(t).flatten(2).transpose(1, 2)
        q, k, v = (
            qkv.view(B, N_tok, mod.num_heads, mod.head_dim * 3)
            .permute(0, 2, 3, 1)
            .split([mod.head_dim, mod.head_dim, mod.head_dim], dim=2)
        )
        attn_store["attn"] = ((q * (mod.head_dim ** -0.5)).transpose(-2, -1) @ k).softmax(-1)[0].detach()
    elif mname == "AIFI":
        pos = mod.build_2d_sincos_position_embedding(W, H, C, like=t).to(t.dtype)
        xf = t.flatten(2).permute(0, 2, 1)
        q = k = xf + pos
        _, w = mod.ma(q, k, value=xf, need_weights=True, average_attn_weights=False)
        attn_store["attn"] = w[0].detach()  # (8, 400, 400)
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
        if type(mm).__name__ in ("Attention", "AAttn", "AIFI"):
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

    levels, cands, boxes, class_order = [], [], [], []
    seg_data = pose_data = cls_data = depth_data = sem_data = rtdetr_data = obb_data = None
    out_shape = None

    if task in ("detect", "seg", "pose", "obb"):
        feats = [ys[j] for j in det.f]
        for li, f in enumerate(feats):
            box = det.cv2[li](f)[0]; cls = det.cv3[li](f)[0]
            sc = cls.sigmoid(); mx, _ = sc.max(0)
            lv_entry = dict(
                stride=int(det.stride[li]), H=f.shape[2], W=f.shape[3], C=f.shape[1],
                heat=png_gray(mx.numpy() ** 0.5, f.shape[2]), maxscore=float(mx.max()),
                _box=box, _sc=sc,
            )
            if task == "obb":
                ang = (det.cv4[li](f)[0, 0].sigmoid() - 0.25) * float(np.pi)
                lv_entry["angleHeat"] = png_gray(ang.numpy(), f.shape[2])
            levels.append(lv_entry)
        raw_out = model(x)
        if task == "obb":
            pred, scores, angles, cls_max, cands, boxes, class_order = decode_obb_detections(raw_out, names, nc=nc)
            out_shape = list(pred.shape)
            obb_data = dict(angleStats=tensor_stats((angles * (180.0 / float(np.pi))).numpy()))
        else:
            proto_t = raw_out[0][1] if isinstance(raw_out[0], tuple) and len(raw_out[0]) > 1 else None
            pred, scores, cls_max, cands, boxes, class_order = decode_detections(raw_out, names, nc=nc, keep_extra=(task != "detect"))
            out_shape = list(pred.shape)
            if task == "seg" and proto_t is not None:
                proto_np = proto_t[0].numpy()
                nm, PH, PW = proto_np.shape
                for b in boxes:
                    mc = np.asarray(b.pop("_extra"), np.float32)
                    logits = np.tensordot(mc, proto_np, axes=([0], [0]))
                    prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
                    x1, y1, x2, y2 = [v * PW / imgsz for v in b["xyxy"]]
                    yy, xx = np.ogrid[:PH, :PW]
                    crop = (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)
                    mask_u8 = ((prob > 0.5) & crop).astype(np.uint8) * 255
                    b["mask"] = b64(cv2.imencode(".png", mask_u8)[1].tobytes(), "image/png")
                    b["mc"] = [round(float(v), 3) for v in mc]
                seg_data = dict(nm=nm, H=PH, W=PW, protos=[dict(idx=k, img=png_gray(proto_np[k], 64)) for k in range(nm)])
            elif task == "pose":
                nk_pts, nk_dim = int(det.kpt_shape[0]), int(det.kpt_shape[1])
                for b in boxes:
                    ex = np.asarray(b.pop("_extra"), np.float32).reshape(nk_pts, nk_dim)
                    b["kpts"] = [[round(float(p[0]), 1), round(float(p[1]), 1), round(float(p[2]), 3)] for p in ex]
                pose_data = dict(kptShape=[nk_pts, nk_dim], kptNames=COCO_KPTS[:nk_pts], skeleton=COCO_SKELETON)
    elif task == "yoloe_seg":
        feats = [ys[j] for j in det.f]
        raw_out = model(x)
        pred_t, proto_t = raw_out[0][0], raw_out[0][1]
        raw_dict = raw_out[1]
        pred, scores, cls_max, cands, boxes, class_order = decode_detections(raw_out, names, nc=nc, keep_extra=True)
        out_shape = list(pred.shape)
        # Reconstruct full 8400 per-anchor max score map (handles both 8400 and filtered-index outputs)
        tot_a = sum(f.shape[2] * f.shape[3] for f in feats)
        sc_max_flat = torch.zeros(tot_a)
        pred_sc_max = scores.max(0).values
        idx_t = raw_dict.get("index")
        if pred_sc_max.shape[0] == tot_a:
            sc_max_flat = pred_sc_max
        elif idx_t is not None and idx_t.dtype == torch.bool and int(idx_t.sum()) == pred_sc_max.shape[0]:
            sc_max_flat[idx_t] = pred_sc_max
        elif idx_t is not None and idx_t.shape[0] == pred_sc_max.shape[0]:
            sc_max_flat[idx_t.long()] = pred_sc_max
        cur_off = 0
        for li, f in enumerate(feats):
            H_f, W_f = f.shape[2], f.shape[3]
            mx = sc_max_flat[cur_off:cur_off + H_f * W_f].view(H_f, W_f)
            cur_off += H_f * W_f
            levels.append(dict(
                stride=int(det.stride[li]), H=H_f, W=W_f, C=f.shape[1],
                heat=png_gray(mx.numpy() ** 0.5, H_f), maxscore=float(mx.max()),
                _box=det.cv2[li](f)[0],
            ))
        proto_np = proto_t[0].numpy()
        nm, PH, PW = proto_np.shape
        for b in boxes:
            mc = np.asarray(b.pop("_extra"), np.float32)
            logits = np.tensordot(mc, proto_np, axes=([0], [0]))
            prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
            x1, y1, x2, y2 = [v * PW / imgsz for v in b["xyxy"]]
            yy, xx = np.ogrid[:PH, :PW]
            crop = (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)
            mask_u8 = ((prob > 0.5) & crop).astype(np.uint8) * 255
            b["mask"] = b64(cv2.imencode(".png", mask_u8)[1].tobytes(), "image/png")
            b["mc"] = [round(float(v), 3) for v in mc]
        seg_data = dict(nm=nm, H=PH, W=PW, protos=[dict(idx=k, img=png_gray(proto_np[k], 64)) for k in range(nm)])
    elif task == "classify":
        raw_out = model(x)
        probs = (raw_out[0] if isinstance(raw_out, tuple) else raw_out)[0]
        logits = (raw_out[1] if isinstance(raw_out, tuple) and len(raw_out) > 1 else probs)[0]
        out_shape = [1, int(probs.shape[0])]
        top_ids = torch.argsort(-probs)[:15].tolist()
        class_order = [int(i) for i in top_ids]
        cls_data = dict(
            nc=int(probs.shape[0]),
            top=[dict(id=int(i), name=names[int(i)], prob=round(float(probs[i]), 5), logit=round(float(logits[i]), 3)) for i in top_ids],
        )
    elif task == "depth":
        raw_out = model(x)
        out_shape = list(raw_out.shape)
        d_np = raw_out[0, 0].numpy()
        inv_np = 1.0 / np.maximum(d_np, 1e-4)
        depth_data = dict(
            H=int(d_np.shape[0]), W=int(d_np.shape[1]),
            min=_r4(d_np.min()), max=_r4(d_np.max()), mean=_r4(d_np.mean()),
            median=_r4(np.median(d_np)), std=_r4(d_np.std()),
            map=png_gray(d_np, 160), invMap=png_gray(inv_np, 160),
            stats=tensor_stats(d_np),
        )
    elif task == "sem":
        raw_out = model(x)
        out_shape = list(raw_out.shape)
        sem_probs = raw_out[0].softmax(0).numpy()  # (19, H, W)
        pred_map = sem_probs.argmax(0)
        SH, SW = pred_map.shape
        rgb = np.zeros((SH, SW, 3), dtype=np.uint8)
        for ci in range(nc):
            col = CITYSCAPES_PALETTE[ci % len(CITYSCAPES_PALETTE)]
            rgb[pred_map == ci] = (col[2], col[1], col[0])  # BGR for cv2
        rgb_big = cv2.resize(rgb, (160, 160), interpolation=cv2.INTER_NEAREST)
        mask_png = b64(cv2.imencode(".png", rgb_big)[1].tobytes(), "image/png")
        tot_px = float(SH * SW)
        shares = []
        for ci in range(nc):
            cnt = int((pred_map == ci).sum())
            col = CITYSCAPES_PALETTE[ci % len(CITYSCAPES_PALETTE)]
            shares.append(dict(
                id=ci, name=names[ci], pixels=cnt, pct=round(100.0 * cnt / tot_px, 2),
                maxProb=round(float(sem_probs[ci].max()), 4),
                color=f"#{col[0]:02x}{col[1]:02x}{col[2]:02x}",
            ))
        shares.sort(key=lambda s: (-s["pixels"], -s["maxProb"]))
        class_order = [s["id"] for s in shares]
        sem_data = dict(H=SH, W=SW, nc=nc, maskImg=mask_png, shares=shares)
    elif task == "rtdetr":
        raw_out = model(x)
        pred_q = raw_out[0][0]  # (300, 6): cx, cy, w, h (0..1), conf, cls
        raw_scores = raw_out[1][3][0].sigmoid()  # (300, 80)
        out_shape = list(raw_out[0].shape)
        q_list = []
        for qi in range(pred_q.shape[0]):
            cx, cy, bw, bh, cf, cl = pred_q[qi].tolist()
            x1 = max(0.0, (cx - bw / 2) * imgsz); y1 = max(0.0, (cy - bh / 2) * imgsz)
            x2 = min(float(imgsz), (cx + bw / 2) * imgsz); y2 = min(float(imgsz), (cy + bh / 2) * imgsz)
            item = dict(q=qi, xyxy=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)], conf=round(cf, 3), cls=int(cl), name=names[int(cl)])
            q_list.append(item)
            if cf >= 0.15:
                cands.append(dict(xyxy=item["xyxy"], conf=item["conf"], cls=item["cls"]))
            if cf >= 0.35:
                boxes.append(dict(xyxy=item["xyxy"], conf=item["conf"], cls=item["cls"], name=item["name"]))
        boxes.sort(key=lambda b: -b["conf"])
        q_list.sort(key=lambda q: -q["conf"])
        cls_max_rt, _ = raw_scores.max(0)
        det_cls = list(dict.fromkeys(b["cls"] for b in boxes))
        class_order = (det_cls + [int(c) for c in torch.argsort(-cls_max_rt).tolist() if int(c) not in det_cls])[:20]
        rtdetr_data = dict(
            numQueries=int(pred_q.shape[0]),
            topQueries=q_list[:20],
            scoreStats=tensor_stats(pred_q[:, 4].numpy()),
        )

for h in attn_hooks:
    h.remove()


def pack_cam_layers(gy_list, rank):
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
    return cls_layers


attn_pool = {} if "attn" in attn_store else None
A_attn = attn_store.get("attn")
AH, AW = attn_store.get("hw", (0, 0))


def make_attn_xy(qname, cx, cy):
    if A_attn is None:
        return None
    qx = min(AW - 1, max(0, int(cx * AW / imgsz)))
    qy = min(AH - 1, max(0, int(cy * AH / imgsz)))
    key = f"{qx},{qy}"
    if key not in attn_pool:
        q = qy * AW + qx
        attn_pool[key] = [png_gray(A_attn[h, q].view(AH, AW).numpy() ** 0.5, AH) for h in range(A_attn.shape[0])]
    return dict(qname=qname, H=AH, W=AW, heads=A_attn.shape[0], qx=qx, qy=qy)


dfl = None
attn = None
classes = {}
reg_max = int(getattr(det, "reg_max", 16)) if task in ("detect", "seg", "pose", "obb", "yoloe_seg") else 0

if task in ("detect", "seg", "pose", "obb"):
    offs = [0]
    for l in levels:
        offs.append(offs[-1] + l["H"] * l["W"])
    n_lv = len(levels)

    def make_dfl(cls_i):
        anchor = int(torch.argmax(scores[cls_i]))
        lv = max(i for i in range(n_lv) if anchor >= offs[i]); local = anchor - offs[lv]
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

    def make_attn(cls_i, dfl_info):
        cls_boxes = [b for b in boxes if b["cls"] == cls_i]
        if cls_boxes:
            cx = (cls_boxes[0]["xyxy"][0] + cls_boxes[0]["xyxy"][2]) / 2
            cy = (cls_boxes[0]["xyxy"][1] + cls_boxes[0]["xyxy"][3]) / 2
        else:
            cx = (dfl_info["gx"] + 0.5) * dfl_info["stride"]
            cy = (dfl_info["gy"] + 0.5) * dfl_info["stride"]
        return make_attn_xy(names[cls_i], cx, cy)

    if max_cam_classes:
        class_order = class_order[:max_cam_classes]
    best_cls = boxes[0]["cls"] if boxes else class_order[0]
    dfl = make_dfl(best_cls)
    attn = make_attn(best_cls, dfl)

    for rank, cid in enumerate(class_order):
        xg = x.clone().requires_grad_(True)
        gy_list = run_layers(model, xg, retain_grad=True)
        clss_g = [det.cv3[li](gy_list[j]) for li, j in enumerate(det.f)]
        all_logits = torch.cat([c.flatten(2) for c in clss_g], dim=2)[0]
        all_probs = all_logits.sigmoid()
        mask = all_probs[cid] > 0.25
        if mask.any():
            target = all_logits[cid][mask].sum()
            used_lv = [f"P{li + 3}/{levels[li]['stride']}" for li in range(n_lv) if mask[offs[li]:offs[li + 1]].any()]
            target_info = f"確信度 0.25 以上の {int(mask.sum())} アンカー（{'・'.join(used_lv)}）のロジット合計から逆伝播"
        else:
            top_a = int(torch.argmax(all_logits[cid]))
            target = all_logits[cid, top_a]
            lv_top = max(i for i in range(n_lv) if top_a >= offs[i])
            sc_top = float(all_probs[cid, top_a].detach())
            sc_txt = f"{sc_top:.4f}" if 0 < sc_top < 0.01 else f"{sc_top:.3f}"
            target_info = f"最大反応アンカー（P{lv_top + 3}/{levels[lv_top]['stride']}, 確信度 {sc_txt}）のロジットから逆伝播"
        target.backward()

        cls_layers = pack_cam_layers(gy_list, rank)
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

elif task == "yoloe_seg":
    offs = [0]
    for l in levels:
        offs.append(offs[-1] + l["H"] * l["W"])
    tot_a = offs[-1]
    n_lv = len(levels)
    idx_t = raw_dict.get("index")
    class_order = class_order[:(max_cam_classes or 15)]

    def _full_scores_for(cid):
        s_vec = scores[cid]
        if s_vec.shape[0] == tot_a:
            return s_vec
        full = torch.zeros(tot_a)
        if idx_t is not None and idx_t.dtype == torch.bool and int(idx_t.sum()) == s_vec.shape[0]:
            full[idx_t] = s_vec
        elif idx_t is not None and idx_t.shape[0] == s_vec.shape[0]:
            full[idx_t.long()] = s_vec
        return full

    def make_dfl_ye(cid):
        full = _full_scores_for(cid)
        anchor = int(torch.argmax(full))
        lv = max(i for i in range(n_lv) if anchor >= offs[i]); local = anchor - offs[lv]
        L = levels[lv]; gy, gx = divmod(local, L["W"])
        if reg_max > 1:
            dist = L["_box"][:, gy, gx].view(4, reg_max).softmax(1)
            probs = [[round(float(p), 4) for p in r] for r in dist]
            expect = [round(float((r * torch.arange(reg_max)).sum()), 3) for r in dist]
        else:
            probs = None
            expect = [round(float(v), 3) for v in L["_box"][:, gy, gx]]
        return dict(
            level=lv, stride=L["stride"], gx=gx, gy=gy, anchor=anchor, cls=names[cid],
            score=round(float(full[anchor]), 5), probs=probs, expect=expect,
        )

    def make_attn_ye(cid, dfl_info):
        cls_boxes = [b for b in boxes if b["cls"] == cid]
        if cls_boxes:
            cx = (cls_boxes[0]["xyxy"][0] + cls_boxes[0]["xyxy"][2]) / 2
            cy = (cls_boxes[0]["xyxy"][1] + cls_boxes[0]["xyxy"][3]) / 2
        else:
            cx = (dfl_info["gx"] + 0.5) * dfl_info["stride"]
            cy = (dfl_info["gy"] + 0.5) * dfl_info["stride"]
        return make_attn_xy(names[cid], cx, cy)

    best_cls = boxes[0]["cls"] if boxes else class_order[0]
    dfl = make_dfl_ye(best_cls)
    attn = make_attn_ye(best_cls, dfl)

    for rank, cid in enumerate(class_order):
        xg = x.clone().requires_grad_(True)
        gy_list = run_layers(model, xg, retain_grad=True)
        ye_out = det([gy_list[j] for j in det.f])
        ye_logits = ye_out[1]["scores"][0, cid]  # (K,)
        ye_probs = ye_logits.sigmoid()
        mask = ye_probs > 0.25
        if mask.any():
            target = ye_logits[mask].sum()
            target_info = f"Prompt-Free 確信度 0.25 以上の {int(mask.sum())} アンカーのロジット合計から逆伝播"
        else:
            top_a = int(torch.argmax(ye_logits))
            target = ye_logits[top_a]
            sc_top = float(ye_probs[top_a].detach())
            target_info = f"最大反応アンカー（確信度 {sc_top:.3f}）のロジットから逆伝播"
        target.backward()
        full_sc = _full_scores_for(cid)
        cls_max_v = float(cls_max[cid])
        scale_hi = max(cls_max_v, 1e-5)
        cls_levels = []
        for li, L in enumerate(levels):
            sl = full_sc[offs[li]:offs[li + 1]].view(L["H"], L["W"])
            cls_levels.append(dict(
                stride=L["stride"], H=L["H"], W=L["W"], C=L["C"],
                heat=png_cam(sl.numpy(), L["H"], hi=scale_hi),
                maxscore=float(sl.max()),
            ))
        cls_dfl = make_dfl_ye(cid)
        classes[str(cid)] = dict(
            id=cid, name=names[cid], maxscore=round(cls_max_v, 5),
            count=sum(1 for b in boxes if b["cls"] == cid),
            method="hirescam", targetInfo=target_info,
            layers=pack_cam_layers(gy_list, rank), levels=cls_levels, dfl=cls_dfl, attn=make_attn_ye(cid, cls_dfl),
        )

    for l in levels:
        l.pop("_box")

elif task == "classify":
    for rank, cid in enumerate(class_order):
        xg = x.clone().requires_grad_(True)
        gy_list = run_layers(model, xg, retain_grad=True)
        cout = det(gy_list[-1])
        logits_g = (cout[1] if isinstance(cout, tuple) and len(cout) > 1 else cout)[0]
        logits_g[cid].backward()
        top_entry = next(t for t in cls_data["top"] if t["id"] == cid)
        classes[str(cid)] = dict(
            id=cid, name=names[cid], maxscore=top_entry["prob"], count=0,
            method="hirescam",
            targetInfo=f"クラス #{cid}「{names[cid]}」の分類ロジット（確率 {top_entry['prob']*100:.1f}%）から逆伝播",
            layers=pack_cam_layers(gy_list, rank),
        )

elif task == "depth":
    attn = make_attn_xy("画像中央", imgsz / 2, imgsz / 2)

elif task == "sem":
    top_sh = sem_data["shares"][0]
    attn = make_attn_xy(top_sh["name"], imgsz / 2, imgsz / 2)
    for rank, cid in enumerate(class_order):
        xg = x.clone().requires_grad_(True)
        gy_list = run_layers(model, xg, retain_grad=True)
        s_logits = det([gy_list[j] for j in det.f])[0]  # (19, H, W)
        pred_c = s_logits.argmax(0) == cid
        if pred_c.any():
            target = s_logits[cid][pred_c].sum()
            ys_c, xs_c = torch.where(pred_c)
            cy_c = float(ys_c.float().mean()) * imgsz / s_logits.shape[1]
            cx_c = float(xs_c.float().mean()) * imgsz / s_logits.shape[2]
            target_info = f"「{names[cid]}」と予測された {int(pred_c.sum())} マスのロジット合計から逆伝播"
        else:
            flat_idx = int(torch.argmax(s_logits[cid]))
            gy_c, gx_c = divmod(flat_idx, s_logits.shape[2])
            target = s_logits[cid, gy_c, gx_c]
            cx_c = (gx_c + 0.5) * imgsz / s_logits.shape[2]
            cy_c = (gy_c + 0.5) * imgsz / s_logits.shape[1]
            target_info = f"最大反応位置 ({gx_c}, {gy_c}) のロジットから逆伝播"
        target.backward()
        sh_info = next(s for s in sem_data["shares"] if s["id"] == cid)
        p_map = sem_probs[cid]
        classes[str(cid)] = dict(
            id=cid, name=names[cid], maxscore=sh_info["maxProb"], count=sh_info["pixels"],
            pct=sh_info["pct"], color=sh_info["color"],
            probImg=png_cam(p_map, min(p_map.shape[0], 128), hi=max(float(p_map.max()), 1e-5)),
            method="hirescam", targetInfo=target_info,
            layers=pack_cam_layers(gy_list, rank),
            attn=make_attn_xy(names[cid], cx_c, cy_c),
        )
    if str(top_sh["id"]) in classes and classes[str(top_sh["id"])].get("attn"):
        attn = classes[str(top_sh["id"])]["attn"]

elif task == "rtdetr":
    best_b = boxes[0] if boxes else None
    if best_b:
        attn = make_attn_xy(best_b["name"], (best_b["xyxy"][0] + best_b["xyxy"][2]) / 2, (best_b["xyxy"][1] + best_b["xyxy"][3]) / 2)
    else:
        attn = make_attn_xy("画像中央", imgsz / 2, imgsz / 2)
    for rank, cid in enumerate(class_order):
        xg = x.clone().requires_grad_(True)
        gy_list = run_layers(model, xg, retain_grad=True)
        rt_g = det([gy_list[j] for j in det.f])
        q_logits = rt_g[1][3][0, :, cid]  # (300,)
        q_probs = q_logits.sigmoid()
        mask = q_probs > 0.35
        if mask.any():
            target = q_logits[mask].sum()
            target_info = f"確信度 0.35 以上の {int(mask.sum())} クエリのロジット合計から逆伝播（NMS 不要）"
        else:
            top_q = int(torch.argmax(q_logits))
            target = q_logits[top_q]
            target_info = f"最大反応クエリ #{top_q}（確信度 {float(q_probs[top_q].detach()):.3f}）のロジットから逆伝播"
        target.backward()
        cls_boxes = [b for b in boxes if b["cls"] == cid]
        if cls_boxes:
            cx_c = (cls_boxes[0]["xyxy"][0] + cls_boxes[0]["xyxy"][2]) / 2
            cy_c = (cls_boxes[0]["xyxy"][1] + cls_boxes[0]["xyxy"][3]) / 2
        else:
            cx_c = cy_c = imgsz / 2
        classes[str(cid)] = dict(
            id=cid, name=names[cid], maxscore=round(float(cls_max_rt[cid]), 5),
            count=len(cls_boxes), method="hirescam", targetInfo=target_info,
            layers=pack_cam_layers(gy_list, rank),
            attn=make_attn_xy(names[cid], cx_c, cy_c),
        )

meta = dict(
    id=cfg["id"], title=cfg["title"], task=("seg" if task == "yoloe_seg" else task), nc=nc, imgsz=imgsz, inCh=in_ch, weights=cfg["weights"],
    n=n_layers, headIdx=head_idx, regMax=reg_max,
    attnLayer=attn_layer if A_attn is not None else None,
    canInfer=cfg["can_infer"],
    cols=cfg["cols"], colOf=cfg["col_of"], rowOf=cfg["row_of"],
    names=cfg["names"], roles=cfg["roles"],
)

# 4585 クラス等では names を参照クラス＋検出クラスのみに絞らず、200 クラス超は classOrder+boxes のみでも十分だが
# 601ch や 4585ch でも names dict 自体は 15〜70KB と軽量なのでそのまま格納（UI ピッカーは classOrder を基準に動作）
data = dict(
    meta=meta, sample=True, source=src_name, orig=[img0.shape[1], img0.shape[0]],
    version=ultralytics.__version__, total_params=int(sum(p.numel() for p in model.parameters())),
    image=jpg(img), names={int(k): v for k, v in names.items()},
    layers=layers, levels=levels, candidates=len(cands), cands=cands, boxes=boxes,
    classOrder=class_order, classes=classes, dfl=dfl, attn=attn, attnPool=attn_pool,
    out_shape=out_shape,
)
if seg_data is not None:
    data["seg"] = seg_data
if pose_data is not None:
    data["pose"] = pose_data
if obb_data is not None:
    data["obb"] = obb_data
if cls_data is not None:
    data["cls"] = cls_data
if depth_data is not None:
    data["depth"] = depth_data
if sem_data is not None:
    data["sem"] = sem_data
if rtdetr_data is not None:
    data["rtdetr"] = rtdetr_data

OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
print(cfg["title"], "->", OUT, OUT.stat().st_size // 1024, "KB cand", len(cands), "boxes", len(boxes), "classes", len(classes))
