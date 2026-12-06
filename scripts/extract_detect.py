"""YOLO11n の Detect Head（self.model[23]）の全中間層を bus.jpg で抽出し、data/detect_data.json に書き出す。

各スケール（P3/8, P4/16, P5/32）について:
  - 入力: x16 / x19 / x22
  - Box 枝 (cv2): cv2.0 (Conv 3x3) → cv2.1 (Conv 3x3) → cv2.2 (Conv2d 1x1, 64ch) → DFL (4辺距離 l,t,r,b)
  - Class 枝 (cv3): cv3.0.0 (DWConv 3x3) → cv3.0.1 (PWConv 1x1) → cv3.1.0 (DWConv 3x3) → cv3.1.1 (PWConv 1x1) → cv3.2 (Conv2d 1x1, 80ch ロジット) → Sigmoid (80ch 確信度)
  - 全 80 クラス（ch 0〜79）のロジット / Sigmoid マップ / cv3 内 HiResCAM / DFL 分布
"""
import json, pathlib, sys
import numpy as np, torch, ultralytics

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import (
    decode_detections, funcs_conv, funcs_conv2d, funcs_dfl, funcs_sigmoid,
    jpg, load_model_and_sample, png_cam, png_gray, run_layers,
)

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "data/detect_data.json")
OUT.parent.mkdir(parents=True, exist_ok=True)

model, img0, img, x, src_name = load_model_and_sample()
names = model.names
det = model.model[-1]


def r4(v):
    return float(f"{float(v):.4g}")


def stats_of(a):
    a = np.asarray(a, np.float32)
    h, e = np.histogram(a, 24)
    return dict(min=r4(a.min()), max=r4(a.max()), mean=r4(a.mean()), std=r4(a.std()),
                hist=h.tolist(), range=[r4(e[0]), r4(e[-1])])


def nparams(m):
    return int(sum(p.numel() for p in m.parameters()))


# Backbone + Neck を実行して Detect への 3 入力 (x16, x19, x22) を取得
with torch.no_grad():
    ys = run_layers(model, x)
    feats = [ys[j].detach() for j in det.f]
    pred, scores, cls_max, cands, boxes, class_order = decode_detections(model(x), names)

IN_NAMES = ["x16", "x19", "x22"]
SCALE_ROLES = ["小さい物体用", "中くらいの物体用", "大きい物体用"]
STAGE_ORDER = ["in", "cv2_0", "cv2_1", "cv2_2", "dfl", "cv3_0_0", "cv3_0_1", "cv3_1_0", "cv3_1_1", "cv3_2", "sig"]

scales_data = []
box_raw_list = []
cls_raw_list = []
cls_sig_list = []

with torch.no_grad():
    for s, f in enumerate(feats):
        stride = int(det.stride[s])
        C_in, H, W = f.shape[1], f.shape[2], f.shape[3]
        cv2_m = det.cv2[s]
        cv3_m = det.cv3[s]

        # Box branch intermediate activations
        b0 = cv2_m[0](f)           # Conv 3x3 (C_in -> 64)
        b1 = cv2_m[1](b0)          # Conv 3x3 (64 -> 64)
        b2 = cv2_m[2](b1)          # Conv2d 1x1 (64 -> 64) = 4 x 16 DFL logits
        # DFL: softmax over 16 bins -> expected distances (4, H, W)
        dfl_prob = b2[0].view(4, 16, H, W).softmax(dim=1)
        bins = torch.arange(16, dtype=torch.float32).view(1, 16, 1, 1)
        dfl_exp = (dfl_prob * bins).sum(dim=1)  # (4, H, W) in grid cells

        # Class branch intermediate activations
        c00 = cv3_m[0][0](f)       # DWConv 3x3 (C_in -> C_in, groups=C_in)
        c01 = cv3_m[0][1](c00)     # PWConv 1x1 (C_in -> 80)
        c10 = cv3_m[1][0](c01)     # DWConv 3x3 (80 -> 80, groups=80)
        c11 = cv3_m[1][1](c10)     # PWConv 1x1 (80 -> 80)
        c2 = cv3_m[2](c11)         # Conv2d 1x1 (80 -> 80 logits)
        csig = c2.sigmoid()        # Sigmoid (80 -> 80 probs)

        box_raw_list.append(b2[0])
        cls_raw_list.append(c2[0])
        cls_sig_list.append(csig[0])

        def pack_stage(sid, branch, title, op, path, code, desc, tensor, params, mean_mode="abs"):
            a = tensor[0].numpy() if tensor.ndim == 4 else tensor.numpy()
            C = a.shape[0]
            std = a.reshape(C, -1).std(1)
            top = np.argsort(-std)[:8]
            ch_pool = {str(int(c)): png_gray(a[int(c)], min(H, 80)) for c in top}
            if mean_mode == "max_sqrt":
                m_img = png_gray(a.max(0) ** 0.5, H)
            elif mean_mode == "mean_raw":
                m_img = png_gray(a.mean(0), H)
            else:
                m_img = png_gray(np.abs(a).mean(0), H)
            return dict(
                id=sid, branch=branch, title=title, op=op, path=path, code=code, desc=desc,
                C=int(C), H=int(H), W=int(W), params=int(params),
                mean=m_img, ch=[dict(idx=int(c)) for c in top], chPool=ch_pool,
                stats=stats_of(a),
            )

        stages = {
            "in": pack_stage(
                "in", "in", f"入力 {IN_NAMES[s]} (P{s+3}/{stride})", f"PAN 出力 · {C_in}ch",
                f"model.{det.f[s]}", f"{IN_NAMES[s]}  # Detect への入力 (1,{C_in},{H},{W})",
                f"Neck (PAN) の L{det.f[s]} から受け取る {SCALE_ROLES[s]}の特徴マップ。ここから Box 枝（cv2.{s}）と Class 枝（cv3.{s}）の 2 本に分岐（Decoupled Head）する。",
                f, 0
            ),
            "cv2_0": pack_stage(
                "cv2_0", "box", "cv2.0 · Conv 3×3", f"Conv({C_in}→64, k=3, s=1)",
                f"model.23.cv2.{s}.0", f"b0 = F.silu(F.batch_norm(F.conv2d({IN_NAMES[s]}, cv2.{s}.0.conv.weight, padding=1), cv2.{s}.0.bn))",
                f"Box 回帰枝の 1 段目。通常の 3×3 畳み込みで {C_in}ch から 64ch へ変換し、物体の輪郭や境界位置を捉える特徴を作る。",
                b0, nparams(cv2_m[0])
            ),
            "cv2_1": pack_stage(
                "cv2_1", "box", "cv2.1 · Conv 3×3", "Conv(64→64, k=3, s=1)",
                f"model.23.cv2.{s}.1", f"b1 = F.silu(F.batch_norm(F.conv2d(b0, cv2.{s}.1.conv.weight, padding=1), cv2.{s}.1.bn))",
                "Box 回帰枝の 2 段目。受容野を広げながら 4 辺の距離予測に向けた空間特徴をさらに洗練する。",
                b1, nparams(cv2_m[1])
            ),
            "cv2_2": pack_stage(
                "cv2_2", "box", "cv2.2 · Conv2d 1×1", "Conv2d(64→64, k=1, bias=True)",
                f"model.23.cv2.{s}.2", f"b2 = F.conv2d(b1, cv2.{s}.2.weight, cv2.{s}.2.bias)",
                "Box 回帰枝の最終 1×1 畳み込み（BatchNorm・SiLU なし）。各マスで「4 辺 × 16 段階の分布（DFL）= 64ch」の生ロジットを出力する。",
                b2, nparams(cv2_m[2])
            ),
            "dfl": pack_stage(
                "dfl", "box", "DFL · 4辺の距離", "softmax(16) → 期待値 (4ch)",
                "model.23.dfl", "dist = (b2.view(1,4,16,-1).softmax(2) * arange(16)).sum(2)  # 左・上・右・下",
                f"64ch を 4×16 に並べて softmax を取り、0〜15 の期待値で各マス中心から 4 辺（左・上・右・下）までの距離（マス単位、×{stride} でピクセル）に変換する。",
                dfl_exp, nparams(det.dfl), mean_mode="mean_raw"
            ),
            "cv3_0_0": pack_stage(
                "cv3_0_0", "cls", "cv3.0.0 · DWConv 3×3", f"DWConv({C_in}→{C_in}, k=3, g={C_in})",
                f"model.23.cv3.{s}.0.0", f"c0 = F.silu(F.batch_norm(F.conv2d({IN_NAMES[s]}, cv3.{s}.0.0.conv.weight, padding=1, groups={C_in}), cv3.{s}.0.0.bn))",
                f"YOLO11 の特徴である Depthwise 分離畳み込みの 1 段目（空間方向）。{C_in} チャンネルを互いに混ぜず、チャンネルごとに独立した 3×3 フィルタを掛けて計算量を抑える。",
                c00, nparams(cv3_m[0][0])
            ),
            "cv3_0_1": pack_stage(
                "cv3_0_1", "cls", "cv3.0.1 · PWConv 1×1", f"Conv({C_in}→80, k=1, s=1)",
                f"model.23.cv3.{s}.0.1", f"c1 = F.silu(F.batch_norm(F.conv2d(c0, cv3.{s}.0.1.conv.weight), cv3.{s}.0.1.bn))",
                f"Depthwise 分離畳み込みの 1 段目（Pointwise 1×1）。{C_in}ch の情報を混合してクラス数と同じ 80ch に変換する。",
                c01, nparams(cv3_m[0][1])
            ),
            "cv3_1_0": pack_stage(
                "cv3_1_0", "cls", "cv3.1.0 · DWConv 3×3", "DWConv(80→80, k=3, g=80)",
                f"model.23.cv3.{s}.1.0", f"c2 = F.silu(F.batch_norm(F.conv2d(c1, cv3.{s}.1.0.conv.weight, padding=1, groups=80), cv3.{s}.1.0.bn))",
                "Depthwise 分離畳み込みの 2 段目（空間方向）。80 チャンネルそれぞれに 3×3 フィルタを掛けて空間的な文脈をさらに集める。",
                c10, nparams(cv3_m[1][0])
            ),
            "cv3_1_1": pack_stage(
                "cv3_1_1", "cls", "cv3.1.1 · PWConv 1×1", "Conv(80→80, k=1, s=1)",
                f"model.23.cv3.{s}.1.1", f"c3 = F.silu(F.batch_norm(F.conv2d(c2, cv3.{s}.1.1.conv.weight), cv3.{s}.1.1.bn))",
                "Depthwise 分離畳み込みの 2 段目（Pointwise 1×1）。80 チャンネル間の相関を組み合わせて、最終分類の直前特徴を作る。",
                c11, nparams(cv3_m[1][1])
            ),
            "cv3_2": pack_stage(
                "cv3_2", "cls", "cv3.2 · Conv2d 1×1", "Conv2d(80→80, k=1, bias=True)",
                f"model.23.cv3.{s}.2", f"logits = F.conv2d(c3, cv3.{s}.2.weight, cv3.{s}.2.bias)",
                "Class 枝の最終 1×1 畳み込み（BatchNorm・SiLU なし）。各マスで COCO 80 クラスの生ロジット（負＝背景、正＝物体候補）を出力する。",
                c2, nparams(cv3_m[2]), mean_mode="mean_raw"
            ),
            "sig": pack_stage(
                "sig", "cls", "Sigmoid · 80ch 確信度", "torch.sigmoid(logits) → 80ch",
                "model.23 (post)", "probs = logits.sigmoid()  # 各クラス 0〜1 の確信度",
                "生ロジットに Sigmoid を適用して 0〜1 のクラス確信度に変換する（多クラス独立なので softmax ではなく sigmoid）。",
                csig, 0, mean_mode="max_sqrt"
            ),
        }
        # DFL の 4 辺マップ（左・上・右・下）を明示的に持たせる
        side_names = ["左 (l)", "上 (t)", "右 (r)", "下 (b)"]
        stages["dfl"]["sides"] = [
            dict(name=side_names[k], img=png_gray(dfl_exp[k].numpy(), H),
                 mean=r4(dfl_exp[k].mean()), max=r4(dfl_exp[k].max()))
            for k in range(4)
        ]
        # 各ステージを PyTorch 関数レベル（F.conv2d / F.batch_norm / F.silu / view / softmax / sigmoid）へ分解
        stages["cv2_0"]["funcs"] = funcs_conv(cv2_m[0], f, f"model.23.cv2.{s}.0", IN_NAMES[s])
        stages["cv2_1"]["funcs"] = funcs_conv(cv2_m[1], b0, f"model.23.cv2.{s}.1", "b0")
        stages["cv2_2"]["funcs"] = funcs_conv2d(cv2_m[2], b1, f"model.23.cv2.{s}.2", "b1", "64ch (4辺×16ビン) の生ロジットを出力する。")
        stages["dfl"]["funcs"] = funcs_dfl(b2, det.dfl, stride)
        stages["cv3_0_0"]["funcs"] = funcs_conv(cv3_m[0][0], f, f"model.23.cv3.{s}.0.0", IN_NAMES[s])
        stages["cv3_0_1"]["funcs"] = funcs_conv(cv3_m[0][1], c00, f"model.23.cv3.{s}.0.1", "c0")
        stages["cv3_1_0"]["funcs"] = funcs_conv(cv3_m[1][0], c01, f"model.23.cv3.{s}.1.0", "c1")
        stages["cv3_1_1"]["funcs"] = funcs_conv(cv3_m[1][1], c10, f"model.23.cv3.{s}.1.1", "c2")
        stages["cv3_2"]["funcs"] = funcs_conv2d(cv3_m[2], c11, f"model.23.cv3.{s}.2", "c3", "COCO 80 クラスの生ロジットを出力する。")
        stages["sig"]["funcs"] = funcs_sigmoid(c2, 80)

        scales_data.append(dict(
            s=s, name=f"P{s+3}/{stride}", role=SCALE_ROLES[s], inName=IN_NAMES[s],
            stride=stride, C_in=int(C_in), H=int(H), W=int(W),
            maxscore=round(float(csig[0].max()), 5),
            boxParams=int(nparams(cv2_m)), clsParams=int(nparams(cv3_m)),
            stages=stages,
        ))

# DFL ヘルパー（指定クラス・全体または指定スケールの最大反応アンカー）
offs = [0]
for sc in scales_data:
    offs.append(offs[-1] + sc["H"] * sc["W"])


def make_dfl_for_scale(cid, s):
    sc_map = cls_sig_list[s][cid]  # (H, W)
    H, W = sc_map.shape
    idx = int(torch.argmax(sc_map))
    gy, gx = divmod(idx, W)
    dist = box_raw_list[s][:, gy, gx].view(4, 16).softmax(1)
    return dict(
        level=s, stride=scales_data[s]["stride"], gx=gx, gy=gy,
        cls=names[cid], score=round(float(sc_map[gy, gx]), 5),
        probs=[[round(float(p), 4) for p in r] for r in dist],
        expect=[round(float((r * torch.arange(16)).sum()), 3) for r in dist],
    )


def make_dfl_global(cid):
    anchor = int(torch.argmax(scores[cid]))
    lv = max(i for i in range(3) if anchor >= offs[i])
    return make_dfl_for_scale(cid, lv)


# 全 80 クラスについて、各スケールの Box 枝 (cv2 / DFL) + Class 枝 (cv3 / ロジット / Sigmoid) のクラス専用可視化を抽出
classes = {}
bins_dfl = torch.arange(16, dtype=torch.float32).view(1, 16, 1, 1)
for rank, cid in enumerate(class_order):
    cls_max_v = float(cls_max[cid])
    scale_hi = max(cls_max_v, 1e-5)
    per_scale = []

    for s in range(3):
        H = scales_data[s]["H"]
        stride = scales_data[s]["stride"]
        cam_side = min(H, 64 if rank < 10 else 40)
        ch_side = min(H, 64)
        cams = {}

        # --- Class 枝 (cv3) 内を逆伝播 ---
        fg = feats[s].clone().requires_grad_(True)
        cv3_m = det.cv3[s]
        c00 = cv3_m[0][0](fg); c00.retain_grad()
        c01 = cv3_m[0][1](c00); c01.retain_grad()
        c10 = cv3_m[1][0](c01); c10.retain_grad()
        c11 = cv3_m[1][1](c10); c11.retain_grad()
        c2 = cv3_m[2](c11)
        logits_c = c2[0, cid]
        probs_c = logits_c.sigmoid()

        mask = probs_c > 0.25
        if mask.any():
            target = logits_c[mask].sum()
            tinfo = f"P{s+3}/{stride} の確信度 0.25 以上 {int(mask.sum())} マスのロジット合計から cv3 内を逆伝播"
        else:
            flat_idx = int(torch.argmax(logits_c))
            gy, gx = divmod(flat_idx, H)
            target = logits_c[gy, gx]
            sc_v = float(probs_c[gy, gx].detach())
            sc_t = f"{sc_v:.4f}" if 0 < sc_v < 0.01 else f"{sc_v:.3f}"
            tinfo = f"P{s+3}/{stride} の最大反応マス ({gx},{gy}, 確信度 {sc_t}) のロジットから cv3 内を逆伝播"
        target.backward()

        for sid, tens in [("in", fg), ("cv3_0_0", c00), ("cv3_0_1", c01), ("cv3_1_0", c10), ("cv3_1_1", c11)]:
            A_t = tens[0].detach()
            G_t = tens.grad[0].detach()
            prod = G_t * A_t
            hr = torch.relu(prod.sum(0)).numpy()
            pos_prod = torch.relu(prod)
            imp = pos_prod.sum(dim=(1, 2)).numpy()
            if float(imp.max()) > 1e-12:
                tot = float(imp.sum()) + 1e-12
                top6 = np.argsort(-imp)[:6]
                ch_list = []
                for c in top6:
                    c = int(c)
                    if float(imp[c]) <= 1e-12:
                        continue
                    item = dict(idx=c, share=round(float(imp[c] / tot), 3))
                    if rank < 10:
                        item["img"] = png_cam(pos_prod[c].numpy(), ch_side)
                    ch_list.append(item)
                cams[sid] = dict(cam=png_cam(hr, cam_side), ch=ch_list)
            else:
                cams[sid] = dict(cam=None, ch=[])

        # --- Box 枝 (cv2) 内を、このクラスのアンカーの箱予測から逆伝播 ---
        fg_b = feats[s].clone().requires_grad_(True)
        cv2_m = det.cv2[s]
        b0 = cv2_m[0](fg_b); b0.retain_grad()
        b1 = cv2_m[1](b0); b1.retain_grad()
        b2 = cv2_m[2](b1); b2.retain_grad()
        dfl_exp_g = (b2[0].view(4, 16, H, H).softmax(dim=1) * bins_dfl).sum(dim=1)  # (4, H, H)
        probs_det = probs_c.detach()
        mask_b = probs_det > 0.25
        if mask_b.any():
            b_target = (dfl_exp_g[:, mask_b] * probs_det[mask_b]).sum()
            binfo = f"P{s+3}/{stride} の「{names[cid]}」検出 {int(mask_b.sum())} マスの DFL 4 辺距離から cv2 内を逆伝播"
        else:
            flat_idx = int(torch.argmax(probs_det))
            gy, gx = divmod(flat_idx, H)
            b_target = dfl_exp_g[:, gy, gx].sum()
            binfo = f"P{s+3}/{stride} の「{names[cid]}」最大反応マス ({gx},{gy}) の DFL 4 辺距離から cv2 内を逆伝播"
        b_target.backward()

        for sid, tens in [("cv2_0", b0), ("cv2_1", b1), ("cv2_2", b2)]:
            A_t = tens[0].detach()
            G_t = tens.grad[0].detach()
            abs_prod = (G_t * A_t).abs()
            hr = abs_prod.sum(0).numpy()
            imp = abs_prod.sum(dim=(1, 2)).numpy()
            if float(imp.max()) > 1e-12:
                tot = float(imp.sum()) + 1e-12
                top6 = np.argsort(-imp)[:6]
                ch_list = []
                for c in top6:
                    c = int(c)
                    if float(imp[c]) <= 1e-12:
                        continue
                    item = dict(idx=c, share=round(float(imp[c] / tot), 3))
                    if rank < 10:
                        item["img"] = png_cam(abs_prod[c].numpy(), ch_side)
                    ch_list.append(item)
                cams[sid] = dict(cam=png_cam(hr, cam_side), ch=ch_list)
            else:
                cams[sid] = dict(cam=None, ch=[])

        # --- DFL 4 辺距離マップをこのクラスの領域だけに重み付け ---
        dfl_np = dfl_exp_g.detach().numpy()  # (4, H, H)
        pr_np = probs_det.numpy()
        pmax = float(pr_np.max())
        if mask_b.any():
            w_cls = np.where(pr_np > 0.25, pr_np / (pmax + 1e-8), 0.0)
        else:
            w_cls = (pr_np / (pmax + 1e-8)) ** 4
        dfl_cam = png_cam((dfl_np.mean(0) * w_cls), cam_side)
        dfl_sides = [
            dict(name=scales_data[s]["stages"]["dfl"]["sides"][k]["name"],
                 img=png_cam(dfl_np[k] * w_cls, min(H, 48)))
            for k in range(4)
        ]

        lg_np = logits_c.detach().numpy()
        per_scale.append(dict(
            maxscore=round(pmax, 5),
            logitImg=png_gray(lg_np, H),
            logitStats=stats_of(lg_np),
            sigImg=png_cam(pr_np, H, hi=scale_hi),
            sigStats=stats_of(pr_np),
            targetInfo=tinfo,
            boxInfo=binfo,
            cams=cams,
            dflCam=dfl_cam,
            dflSides=dfl_sides,
            dfl=make_dfl_for_scale(cid, s),
        ))

    cls_count = sum(1 for b in boxes if b["cls"] == cid)
    classes[str(cid)] = dict(
        id=cid, name=names[cid], maxscore=round(cls_max_v, 5), count=cls_count,
        dfl=make_dfl_global(cid), scales=per_scale,
    )

best_cls = boxes[0]["cls"] if boxes else class_order[0]
data = dict(
    source=src_name, orig=[img0.shape[1], img0.shape[0]], version=ultralytics.__version__,
    detectParams=int(nparams(det)), image=jpg(img),
    names={int(k): v for k, v in names.items()},
    stageOrder=STAGE_ORDER, scales=scales_data,
    candidates=len(cands), cands=cands, boxes=boxes,
    dfl=make_dfl_global(best_cls),
    classOrder=class_order, classes=classes,
)
json.dump(data, open(OUT, "w"), separators=(",", ":"))
print(OUT, OUT.stat().st_size // 1024, "KB", "scales", len(scales_data), "classes", len(classes), "boxes", len(boxes))
