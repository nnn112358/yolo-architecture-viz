"""既存 4 特殊ヘッド（Classify / Depth / SemanticSegment / RTDETRDecoder）の Head 詳細可視化データを抽出する。

使い方:
  python scripts/extract_special_head.py --model yolov8_cls
  python scripts/extract_special_head.py --model yolo26_depth
  python scripts/extract_special_head.py --model yolo26_sem
  python scripts/extract_special_head.py --model rtdetr_l
"""
import argparse, json, pathlib, sys
import cv2, numpy as np, torch, torch.nn.functional as F, ultralytics

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import (
    MODELS, REPO_ROOT, b64, conv_stage_code,
    funcs_conv, funcs_conv2d, funcs_convt, fuse_for_inference,
    jpg, load_model_and_sample, nparams, pack_stage, png_cam, png_gray, r4, run_layers, stats_of,
)

CITYSCAPES_PALETTE = [
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153),
    (153, 153, 153), (250, 170, 30), (220, 220, 0), (107, 142, 35), (152, 251, 152),
    (70, 130, 180), (220, 20, 60), (255, 0, 0), (0, 0, 142), (0, 0, 70),
    (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32),
]

SPECIAL_MODELS = ["yolov8_cls", "yolo26_depth", "yolo26_sem", "rtdetr_l"]


def pack_vec_stage(sid, branch, title, op, path, code, desc, vec, params):
    """1D / 2D ベクトル・行列テンソル（Classify Linear や RT-DETR クエリなど）をステージ形式にパックする。"""
    a = vec.detach().float().numpy()
    m = a.reshape(-1, a.shape[-1]) if a.ndim >= 2 else a.reshape(1, -1)
    R, Cn = m.shape
    side_w = min(max(Cn, 16), 96)
    side_h = min(max(R, 16), 96)
    m_img = png_gray(cv2.resize(m.astype(np.float32), (side_w, side_h), interpolation=cv2.INTER_AREA), max(side_w, side_h))
    return dict(
        id=sid, branch=branch, title=title, op=op, path=path, code=code, desc=desc,
        C=int(m.shape[-1]), H=int(R), W=int(Cn), params=int(params),
        mean=m_img, ch=[], chPool={}, stats=stats_of(a), isVec=True,
    )


def pack_vec_fn(op, label, fam, path, mod, weights, in_t, out_t, params, code, desc, same_as_stage=False):
    entry = dict(
        op=op, label=label, fam=fam, path=path, mod=mod, weights=weights,
        inShape=list(in_t.shape), outShape=list(out_t.shape), params=int(params),
        code=code, desc=desc,
    )
    if same_as_stage:
        entry["sameAsStage"] = True
    else:
        a = out_t.detach().float().numpy()
        m = a.reshape(-1, a.shape[-1]) if a.ndim >= 2 else a.reshape(1, -1)
        m_img = png_gray(cv2.resize(m.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA), 64)
        entry.update(mean=m_img, ch=[], stats=stats_of(a))
    return entry


def extract_classify(cfg, model, img0, img, x, src_name):
    names = model.names
    det = model.model[-1]
    head_idx = len(model.model) - 1
    with torch.no_grad():
        ys = run_layers(model, x)
        fin = ys[-1].detach()
        c_out = det.conv(fin)
        p_out = det.pool(c_out)
        flat = p_out.flatten(1)
        logits = det.linear(det.drop(flat))
        probs = logits.softmax(1)

    C_in, H, W = fin.shape[1], fin.shape[2], fin.shape[3]
    C_mid = int(det.conv.conv.out_channels)
    nc = int(det.linear.out_features)
    top_ids = torch.argsort(-probs[0])[:15].tolist()
    class_order = [int(i) for i in top_ids]

    stages = {
        "in": pack_stage(
            "in", "in", f"入力 x{head_idx - 1} (P5/32)", f"Backbone 出力 · {C_in}ch",
            f"model.{head_idx - 1}", f"x{head_idx - 1}  # Classify への入力 (1,{C_in},{H},{W})",
            f"Backbone 最終層から受け取る {H}×{W} 解像度・{C_in}ch の特徴マップ。",
            fin, 0,
        ),
        "conv": pack_stage(
            "conv", "cls", "conv · Conv 1×1", f"Conv({C_in}→{C_mid}, k=1)",
            f"model.{head_idx}.conv", conv_stage_code("h0", f"x{head_idx - 1}", "conv", det.conv),
            f"1×1 畳み込みでチャンネル数を {C_in}ch から {C_mid}ch へ拡張し、ImageNet {nc} クラス識別に十分な表現幅を作る。",
            c_out, nparams(det.conv),
        ),
        "pool": pack_vec_stage(
            "pool", "cls", "pool · GlobalAvgPool", f"AdaptiveAvgPool2d(1) → {C_mid}",
            f"model.{head_idx}.pool", f"h1 = F.adaptive_avg_pool2d(h0, 1).flatten(1)  # (1,{C_mid})",
            f"各チャンネルの {H}×{W} 空間平均を取り、位置に依存しない {C_mid} 次元の画像特徴ベクトルへ集約する。",
            flat, 0,
        ),
        "linear": pack_vec_stage(
            "linear", "cls", f"linear · Linear ({nc}ch)", f"Linear({C_mid}→{nc})",
            f"model.{head_idx}.linear", "logits = F.linear(h1, linear.weight, linear.bias)",
            f"全結合層で {C_mid} 次元特徴から ImageNet {nc} クラスの生ロジットを計算する。",
            logits, nparams(det.linear),
        ),
        "softmax": pack_vec_stage(
            "softmax", "cls", f"Softmax · {nc} クラス確率", f"softmax(dim=1) → {nc}",
            f"model.{head_idx} (post)", "probs = logits.softmax(dim=1)  # 合計 = 1.0",
            f"生ロジットに Softmax を適用して {nc} クラスの確率分布へ変換する。",
            probs, 0,
        ),
    }
    stages["conv"]["funcs"] = funcs_conv(det.conv, fin, f"model.{head_idx}.conv", f"x{head_idx - 1}")
    stages["pool"]["funcs"] = [
        pack_vec_fn("F.adaptive_avg_pool2d", "GlobalAvgPool (1×1)", "router", f"model.{head_idx}.pool", "AdaptiveAvgPool2d(1)", "", c_out, p_out, 0,
                    "p = F.adaptive_avg_pool2d(h0, 1)", "7×7 の空間平均を各チャンネルで計算する。"),
        pack_vec_fn("Tensor.flatten", "flatten(1)", "structure", f"model.{head_idx}", "flatten(1)", "", p_out, flat, 0,
                    "h1 = p.flatten(1)", "(1, 1280, 1, 1) を (1, 1280) のベクトルへ整形する。", same_as_stage=True),
    ]
    stages["linear"]["funcs"] = [
        pack_vec_fn("F.linear", f"F.linear ({C_mid}→{nc})", "conv", f"model.{head_idx}.linear", repr(det.linear),
                    f"weight:{tuple(det.linear.weight.shape)}, bias:{tuple(det.linear.bias.shape)}",
                    flat, logits, nparams(det.linear), "logits = F.linear(h1, linear.weight, linear.bias)",
                    f"1280 次元ベクトルと重み行列の積で {nc} クラスの生ロジットを得る。", same_as_stage=True),
    ]
    stages["softmax"]["funcs"] = [
        pack_vec_fn("Tensor.softmax", f"softmax ({nc}ch)", "output", f"model.{head_idx} (post)", "softmax(dim=1)", "",
                    logits, probs, 0, "probs = logits.softmax(dim=1)", "生ロジットを確率分布に変換する。", same_as_stage=True),
    ]

    # Per-class HiResCAM on in & conv
    classes = {}
    for rank, cid in enumerate(class_order):
        fg = fin.clone().detach().requires_grad_(True)
        cg = det.conv(fg); cg.retain_grad()
        lg = det.linear(det.drop(det.pool(cg).flatten(1)))
        model.zero_grad()
        lg[0, cid].backward()
        cams = {}
        for sid, yt in [("in", fg), ("conv", cg)]:
            A_t = yt[0].detach(); G_t = yt.grad[0].detach()
            prod = G_t * A_t
            hr = torch.relu(prod.sum(0)).numpy()
            imp = torch.relu(prod).sum(dim=(1, 2)).numpy()
            if float(imp.max()) > 1e-12:
                tot = float(imp.sum()) + 1e-12
                chs = [dict(idx=int(ci), share=round(float(imp[int(ci)] / tot), 3),
                            img=png_gray(A_t[int(ci)].numpy(), 48) if rank < 10 else None)
                       for ci in np.argsort(-imp)[:6] if float(imp[int(ci)]) > 1e-12]
                cams[sid] = dict(cam=png_cam(hr, 64), ch=chs)
            else:
                cams[sid] = dict(cam=None, ch=[])
        pr_v = round(float(probs[0, cid]), 5)
        classes[str(cid)] = dict(
            id=cid, name=names[cid], maxscore=pr_v, count=0,
            scales=[dict(maxscore=pr_v, targetInfo=f"クラス #{cid}「{names[cid]}」（確率 {pr_v*100:.1f}%）のロジットから逆伝播", cams=cams)],
        )

    cls_data = dict(
        nc=nc,
        top=[dict(id=int(i), name=names[int(i)], prob=round(float(probs[0, i]), 5), logit=round(float(logits[0, i]), 3)) for i in top_ids],
    )
    branches = [dict(title=f"CLASSIFY HEAD ({nparams(det):,}p)", ids=["conv", "pool", "linear", "softmax"])]
    stage_order = ["in", "conv", "pool", "linear", "softmax"]
    return dict(
        headType="classify", modelId=cfg["id"], title=f"{cfg['title']} Classify Head",
        parentPage=cfg["out_html"], parentLabel=f"← {cfg['title']} 全体",
        headCls="Classify", regMax=0, outShape=[1, nc], imgsz=224,
        inNames=[f"x{head_idx - 1}"], branches=branches, stageOrder=stage_order,
        camStages=["in", "conv"],
        source=src_name, orig=[img0.shape[1], img0.shape[0]], version=ultralytics.__version__,
        detectParams=nparams(det), image=jpg(img), names={int(k): v for k, v in names.items()},
        scales=[dict(s=0, name="P5/32", stride=32, inName=f"x{head_idx - 1}", role="画像全体分類",
                     C_in=C_in, H=H, W=W, maxscore=round(float(probs[0].max()), 5), stages=stages)],
        boxes=[], cands=[], classOrder=class_order, classes=classes, cls=cls_data,
    )


def extract_depth(cfg, model, img0, img, x, src_name):
    det = model.model[-1]
    head_idx = len(model.model) - 1
    with torch.no_grad():
        ys = run_layers(model, x)
        feats = [ys[j].detach() for j in det.f]
        p0 = det.proj[0](feats[0])  # (1, 256, 80, 80)
        p1 = det.proj[1](feats[1])  # (1, 256, 40, 40)
        p2 = det.proj[2](feats[2])  # (1, 256, 20, 20)
        up1 = F.interpolate(p2, scale_factor=2, mode="bilinear", align_corners=True)
        add1 = up1 + p1
        r1_0 = det.refine[1][0](add1)
        r1 = det.refine[1][1](r1_0)
        up0 = F.interpolate(r1, scale_factor=2, mode="bilinear", align_corners=True)
        add0 = up0 + p0
        r0_0 = det.refine[0][0](add0)
        r0 = det.refine[0][1](r0_0)
        h0 = det.head[0](r0)
        h1 = det.head[1](h0)
        h2 = det.head[2](h1)
        h3 = det.head[3](h2)
        log_d = h3.clamp(-4.0, 5.0)
        depth = torch.exp(det.cal_a * log_d + det.cal_b)

    d_np = depth[0, 0].numpy()
    inv_np = 1.0 / np.maximum(d_np, 1e-4)
    in_names = [f"x{j}" for j in det.f]

    stages = {
        "in": pack_stage(
            "in", "in", f"3 スケール入力 ({'+'.join(in_names)})", "P3 80×80 · P4 40×40 · P5 20×20",
            f"model.{det.f[0]}", f"[{', '.join(in_names)}]  # PAN 3 スケール出力",
            "PAN の P3 (64ch, 80×80)・P4 (128ch, 40×40)・P5 (256ch, 20×20) を Depth Head へ入力する。",
            feats[0], 0,
        ),
        "proj_2": pack_stage("proj_2", "proj", "proj.2 · P5 1×1", "Conv(256→256, k=1)", f"model.{head_idx}.proj.2",
                             conv_stage_code("p2", in_names[2], "proj.2", det.proj[2]),
                             "最深 P5 (20×20) を 256ch の統一次元へ射影する。", p2, nparams(det.proj[2])),
        "proj_1": pack_stage("proj_1", "proj", "proj.1 · P4 1×1", "Conv(128→256, k=1)", f"model.{head_idx}.proj.1",
                             conv_stage_code("p1", in_names[1], "proj.1", det.proj[1]),
                             "P4 (40×40) を 256ch の統一次元へ射影する。", p1, nparams(det.proj[1])),
        "proj_0": pack_stage("proj_0", "proj", "proj.0 · P3 1×1", "Conv(64→256, k=1)", f"model.{head_idx}.proj.0",
                             conv_stage_code("p0", in_names[0], "proj.0", det.proj[0]),
                             "最高解像度 P3 (80×80) を 256ch の統一次元へ射影する。", p0, nparams(det.proj[0])),
        "refine_1": pack_stage("refine_1", "fuse", "refine.1 · P5+P4 (40×40)", "Up×2 + Add + 2×Conv(256, k=3)", f"model.{head_idx}.refine.1",
                               "r1 = refine[1](interpolate(p2, ×2) + p1)",
                               "P5 を 2 倍アップサンプルして P4 に加算し、3×3 Conv 2 段で 40×40 の空間奥行き特徴を融合する。",
                               r1, nparams(det.refine[1])),
        "refine_0": pack_stage("refine_0", "fuse", "refine.0 · +P3 (80×80)", "Up×2 + Add + 2×Conv(256, k=3)", f"model.{head_idx}.refine.0",
                               "r0 = refine[0](interpolate(r1, ×2) + p0)",
                               "40×40 の融合特徴を 2 倍アップサンプルして P3 に加算し、80×80 の高精細奥行き特徴を作る。",
                               r0, nparams(det.refine[0])),
        "head_0": pack_stage("head_0", "dec", "head.0 · Conv 3×3", "Conv(256→128, k=3)", f"model.{head_idx}.head.0",
                             conv_stage_code("h0", "r0", "head.0", det.head[0], padding=1),
                             "256ch → 128ch へ絞り込みながらアップサンプル直前の特徴を整える。", h0, nparams(det.head[0])),
        "head_up": pack_stage("head_up", "dec", "head.1 · ConvT 2×2 ↑2", "ConvTranspose2d(128→128, k=2, s=2)", f"model.{head_idx}.head.1",
                              "h1 = F.conv_transpose2d(h0, head.1.weight, head.1.bias, stride=2)",
                              "転置畳み込みで解像度を 80×80 → 160×160（2 倍）へ引き上げる。", h1, nparams(det.head[1])),
        "head_2": pack_stage("head_2", "dec", "head.2 · Conv 3×3", "Conv(128→64, k=3)", f"model.{head_idx}.head.2",
                             conv_stage_code("h2", "h1", "head.2", det.head[2], padding=1),
                             "160×160 解像度で 128ch → 64ch へ洗練し、物体境界の段差を滑らかにする。", h2, nparams(det.head[2])),
        "head_out": pack_stage("head_out", "dec", "head.3 · Depth (1ch)", "Conv2d(64→1) → Clamp → Exp", f"model.{head_idx}.head.3",
                               "depth = torch.exp(cal_a * F.conv2d(h2, head.3).clamp(-4, 5) + cal_b)",
                               "1×1 Conv で対数深度を予測し、[-4, 5] でクリップしてから exp で正の推定深度マップ (1,1,160,160) を得る。",
                               depth, nparams(det.head[3]), mean_mode="mean_raw"),
    }
    stages["proj_2"]["funcs"] = funcs_conv(det.proj[2], feats[2], f"model.{head_idx}.proj.2", in_names[2])
    stages["proj_1"]["funcs"] = funcs_conv(det.proj[1], feats[1], f"model.{head_idx}.proj.1", in_names[1])
    stages["proj_0"]["funcs"] = funcs_conv(det.proj[0], feats[0], f"model.{head_idx}.proj.0", in_names[0])
    stages["refine_1"]["funcs"] = [
        *funcs_conv(det.refine[1][0], add1, f"model.{head_idx}.refine.1.0", "up1+p1"),
        *funcs_conv(det.refine[1][1], r1_0, f"model.{head_idx}.refine.1.1", "r1_0"),
    ]
    stages["refine_0"]["funcs"] = [
        *funcs_conv(det.refine[0][0], add0, f"model.{head_idx}.refine.0.0", "up0+p0"),
        *funcs_conv(det.refine[0][1], r0_0, f"model.{head_idx}.refine.0.1", "r0_0"),
    ]
    stages["head_0"]["funcs"] = funcs_conv(det.head[0], r0, f"model.{head_idx}.head.0", "r0")
    stages["head_up"]["funcs"] = funcs_convt(det.head[1], h0, f"model.{head_idx}.head.1", "h0")
    stages["head_2"]["funcs"] = funcs_conv(det.head[2], h1, f"model.{head_idx}.head.2", "h1")
    stages["head_out"]["funcs"] = [
        dict(op="F.conv2d", label="F.conv2d (1×1, bias)", fam="conv", path=f"model.{head_idx}.head.3",
             mod=repr(det.head[3]), weights=f"weight:{tuple(det.head[3].weight.shape)}, bias:{tuple(det.head[3].bias.shape)}",
             inShape=list(h2.shape), outShape=list(h3.shape), params=nparams(det.head[3]),
             code="raw = F.conv2d(h2, head.3.weight, head.3.bias)", desc="64ch から 1ch の生対数深度を予測する。",
             mean=png_gray(h3[0, 0].numpy(), 64), ch=[], stats=stats_of(h3.numpy())),
        dict(op="Tensor.clamp", label="clamp(-4, 5)", fam="ff", path=f"model.{head_idx}", mod="clamp(-4.0, 5.0)", weights="",
             inShape=list(h3.shape), outShape=list(log_d.shape), params=0,
             code="log_d = raw.clamp(-4.0, 5.0)", desc="対数深度を安全な範囲 [-4, 5] に制限する。",
             mean=png_gray(log_d[0, 0].numpy(), 64), ch=[], stats=stats_of(log_d.numpy())),
        dict(op="torch.exp", label="torch.exp → depth", fam="output", path=f"model.{head_idx}", mod="torch.exp", weights="",
             inShape=list(log_d.shape), outShape=list(depth.shape), params=0,
             code="depth = torch.exp(cal_a * log_d + cal_b)", desc="指数変換で正の推定深度マップ d > 0 を得る。",
             sameAsStage=True),
    ]

    depth_data = dict(
        H=int(d_np.shape[0]), W=int(d_np.shape[1]),
        min=r4(d_np.min()), max=r4(d_np.max()), mean=r4(d_np.mean()),
        median=r4(np.median(d_np)), std=r4(d_np.std()),
        map=png_gray(d_np, 160), invMap=png_gray(inv_np, 160), stats=stats_of(d_np),
    )
    branches = [
        dict(title=f"3-SCALE PROJ ({nparams(det.proj):,}p)", ids=["proj_2", "proj_1", "proj_0"]),
        dict(title=f"FPN FUSE ({nparams(det.refine[0]) + nparams(det.refine[1]):,}p)", ids=["refine_1", "refine_0"]),
        dict(title=f"DEPTH DECODER ({nparams(det.head):,}p)", ids=["head_0", "head_up", "head_2", "head_out"]),
    ]
    stage_order = ["in", "proj_2", "proj_1", "proj_0", "refine_1", "refine_0", "head_0", "head_up", "head_2", "head_out"]
    return dict(
        headType="depth", modelId=cfg["id"], title=f"{cfg['title']} Depth Head",
        parentPage=cfg["out_html"], parentLabel=f"← {cfg['title']} 全体",
        headCls="Depth", regMax=0, outShape=list(depth.shape),
        inNames=in_names, branches=branches, stageOrder=stage_order, camStages=[],
        source=src_name, orig=[img0.shape[1], img0.shape[0]], version=ultralytics.__version__,
        detectParams=nparams(det.proj) + nparams(det.refine[0]) + nparams(det.refine[1]) + nparams(det.head),
        image=jpg(img), names={0: "depth"},
        scales=[dict(s=0, name="3-Scale → 160×160", stride=4, inName="+".join(in_names), role="単眼深度推定",
                     C_in=64, H=160, W=160, maxscore=1.0, stages=stages)],
        boxes=[], cands=[], classOrder=[], classes={}, depth=depth_data,
    )


def extract_sem(cfg, model, img0, img, x, src_name):
    names = model.names
    det = model.model[-1]
    head_idx = len(model.model) - 1
    nc = int(det.classifier[1].out_channels)
    with torch.no_grad():
        ys = run_layers(model, x)
        p3 = ys[det.f[0]].detach()
        c0 = det.classifier[0](p3)
        logits = det.classifier[1](c0)
        probs = logits.softmax(1)

    sem_probs = probs[0].numpy()
    pred_map = sem_probs.argmax(0)
    SH, SW = pred_map.shape
    rgb = np.zeros((SH, SW, 3), dtype=np.uint8)
    for ci in range(nc):
        col = CITYSCAPES_PALETTE[ci % len(CITYSCAPES_PALETTE)]
        rgb[pred_map == ci] = (col[2], col[1], col[0])
    rgb_big = cv2.resize(rgb, (160, 160), interpolation=cv2.INTER_NEAREST)
    mask_png = b64(cv2.imencode(".png", rgb_big)[1].tobytes(), "image/png")
    tot_px = float(SH * SW)
    shares = []
    for ci in range(nc):
        cnt = int((pred_map == ci).sum())
        col = CITYSCAPES_PALETTE[ci % len(CITYSCAPES_PALETTE)]
        shares.append(dict(id=ci, name=names[ci], pixels=cnt, pct=round(100.0 * cnt / tot_px, 2),
                           maxProb=round(float(sem_probs[ci].max()), 4),
                           color=f"#{col[0]:02x}{col[1]:02x}{col[2]:02x}"))
    shares.sort(key=lambda s: (-s["pixels"], -s["maxProb"]))
    class_order = [s["id"] for s in shares]

    in_name = f"x{det.f[0]}"
    C_in, H, W = p3.shape[1], p3.shape[2], p3.shape[3]
    C_mid = int(det.classifier[0].conv.out_channels)
    stages = {
        "in": pack_stage("in", "in", f"入力 {in_name} (P3/8)", f"FPN 出力 · {C_in}ch", f"model.{det.f[0]}",
                         f"{in_name}  # SemanticSegment への入力 (1,{C_in},{H},{W})",
                         f"FPN の最高解像度 P3 ({H}×{W}) 特徴を受け取る（推論時は主枝のみ実行、aux_head は学習専用）。", p3, 0),
        "cls_0": pack_stage("cls_0", "sem", "classifier.0 · Conv 3×3", f"Conv({C_in}→{C_mid}, k=3)", f"model.{head_idx}.classifier.0",
                            conv_stage_code("s0", in_name, "classifier.0", det.classifier[0], padding=1),
                            f"3×3 畳み込みで {H}×{W} の各ピクセル周辺文脈を集約し、意味領域の境界を捉える。", c0, nparams(det.classifier[0])),
        "cls_1": pack_stage("cls_1", "sem", f"classifier.1 · {nc}ch ロジット", f"Conv2d({C_mid}→{nc}, k=1)", f"model.{head_idx}.classifier.1",
                            "logits = F.conv2d(s0, classifier.1.weight, classifier.1.bias)",
                            f"1×1 畳み込みで Cityscapes {nc} クラスのピクセル単位生ロジットを出力する。", logits, nparams(det.classifier[1]), mean_mode="mean_raw"),
        "softmax": pack_stage("softmax", "sem", f"Softmax / ArgMax ({nc}ch)", "softmax(dim=1) → argmax", f"model.{head_idx} (post)",
                              "probs = logits.softmax(dim=1); pred = probs.argmax(dim=1)",
                              f"各ピクセルで {nc} クラスの確率を計算し、最大確率クラスを割り当てる（ONNX では 8 倍拡大後 ArgMax）。", probs, 0, mean_mode="max_sqrt"),
    }
    stages["cls_0"]["funcs"] = funcs_conv(det.classifier[0], p3, f"model.{head_idx}.classifier.0", in_name)
    stages["cls_1"]["funcs"] = funcs_conv2d(det.classifier[1], c0, f"model.{head_idx}.classifier.1", "s0", f"Cityscapes {nc} クラスの生ロジットを出力。")
    stages["softmax"]["funcs"] = [
        dict(op="Tensor.softmax", label=f"softmax ({nc}ch)", fam="output", path=f"model.{head_idx} (post)",
             mod="softmax(dim=1)", weights="", inShape=list(logits.shape), outShape=list(probs.shape), params=0,
             code="probs = logits.softmax(dim=1)", desc="各ピクセルでクラス確率分布を計算する。", sameAsStage=True),
    ]

    classes = {}
    for rank, cid in enumerate(class_order):
        fg = p3.clone().detach().requires_grad_(True)
        c0_g = det.classifier[0](fg); c0_g.retain_grad()
        lg = det.classifier[1](c0_g)[0]
        pred_c = lg.argmax(0) == cid
        if pred_c.any():
            target = lg[cid][pred_c].sum()
            tinfo = f"「{names[cid]}」と予測された {int(pred_c.sum())} マスのロジット合計から逆伝播"
        else:
            flat = int(torch.argmax(lg[cid]))
            gy, gx = divmod(flat, W)
            target = lg[cid, gy, gx]
            tinfo = f"最大反応位置 ({gx}, {gy}) のロジットから逆伝播"
        model.zero_grad()
        target.backward()
        cams = {}
        for sid, yt in [("in", fg), ("cls_0", c0_g)]:
            A_t = yt[0].detach(); G_t = yt.grad[0].detach()
            prod = G_t * A_t
            hr = torch.relu(prod.sum(0)).numpy()
            imp = torch.relu(prod).sum(dim=(1, 2)).numpy()
            if float(imp.max()) > 1e-12:
                tot = float(imp.sum()) + 1e-12
                chs = [dict(idx=int(ci), share=round(float(imp[int(ci)] / tot), 3),
                            img=png_gray(A_t[int(ci)].numpy(), 64) if rank < 10 else None)
                       for ci in np.argsort(-imp)[:6] if float(imp[int(ci)]) > 1e-12]
                cams[sid] = dict(cam=png_cam(hr, 80), ch=chs)
            else:
                cams[sid] = dict(cam=None, ch=[])
        sh = next(s for s in shares if s["id"] == cid)
        p_map = sem_probs[cid]
        classes[str(cid)] = dict(
            id=cid, name=names[cid], maxscore=sh["maxProb"], count=sh["pixels"], pct=sh["pct"], color=sh["color"],
            probImg=png_cam(p_map, 80, hi=max(float(p_map.max()), 1e-5)),
            scales=[dict(maxscore=sh["maxProb"], targetInfo=tinfo, cams=cams,
                         logitImg=png_gray(logits[0, cid].numpy(), 80),
                         sigImg=png_cam(p_map, 80, hi=max(float(p_map.max()), 1e-5)))],
        )

    branches = [dict(title=f"SEMANTIC CLASSIFIER ({nparams(det.classifier):,}p)", ids=["cls_0", "cls_1", "softmax"])]
    return dict(
        headType="sem", modelId=cfg["id"], title=f"{cfg['title']} SemanticSegment Head",
        parentPage=cfg["out_html"], parentLabel=f"← {cfg['title']} 全体",
        headCls="SemanticSegment", regMax=0, outShape=list(logits.shape),
        inNames=[in_name], branches=branches, stageOrder=["in", "cls_0", "cls_1", "softmax"],
        camStages=["in", "cls_0"],
        source=src_name, orig=[img0.shape[1], img0.shape[0]], version=ultralytics.__version__,
        detectParams=nparams(det.classifier), image=jpg(img), names={int(k): v for k, v in names.items()},
        scales=[dict(s=0, name="P3/8 (80×80)", stride=8, inName=in_name, role="ピクセル意味分類",
                     C_in=C_in, H=H, W=W, maxscore=1.0, stages=stages)],
        boxes=[], cands=[], classOrder=class_order, classes=classes,
        sem=dict(H=SH, W=SW, nc=nc, maskImg=mask_png, shares=shares),
    )


def extract_rtdetr(cfg, model, img0, img, x, src_name):
    names = model.names
    det = model.model[-1]
    head_idx = len(model.model) - 1
    imgsz = 640
    dec_outs = []
    hooks = []

    def _make_dec_hook(li):
        def _h(mod, inp, out):
            dec_outs.append((li, out.detach()))
        return _h

    for li, dlayer in enumerate(det.decoder.layers):
        hooks.append(dlayer.register_forward_hook(_make_dec_hook(li)))

    with torch.no_grad():
        ys = run_layers(model, x)
        feats = [ys[j].detach() for j in det.f]
        p_feats = [det.input_proj[i](feats[i]) for i in range(3)]
        raw_out = det(feats)
    for h in hooks:
        h.remove()

    pred_q = raw_out[0][0]  # (300, 6)
    dec_bboxes_all, dec_scores_all, enc_bboxes, enc_scores, _dn_meta = raw_out[1]
    raw_scores = dec_scores_all[-1, 0].sigmoid()  # (300, 80)
    cands, boxes, q_list = [], [], []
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

    in_names = [f"x{j}" for j in det.f]
    stages = {
        "in": pack_stage("in", "in", f"3 スケール入力 ({'+'.join(in_names)})", "P3 80×80 · P4 40×40 · P5 20×20",
                         f"model.{det.f[0]}", f"[{', '.join(in_names)}]  # Hybrid Encoder 出力",
                         "PAN から受け取る 3 スケール特徴マップ（計 8,400 トークン）を RTDETRDecoder へ入力する。", feats[0], 0),
    }
    for si in range(3):
        c_in = int(feats[si].shape[1])
        H_s = int(feats[si].shape[2])
        stages[f"proj_{si}"] = pack_stage(
            f"proj_{si}", "proj", f"input_proj.{si} · P{si+3}", f"Conv2d({c_in}→256, k=1)",
            f"model.{head_idx}.input_proj.{si}", f"p{si} = input_proj[{si}]({in_names[si]})  # (1,256,{H_s},{H_s})",
            f"P{si+3} ({H_s}×{H_s}) のチャンネル数をデコーダ共通の d_model=256 に揃える。",
            p_feats[si], nparams(det.input_proj[si]),
        )
        stages[f"proj_{si}"]["funcs"] = [
            dict(op="F.conv2d", label=f"F.conv2d (1×1 →256)", fam="conv", path=f"model.{head_idx}.input_proj.{si}.0",
                 mod=repr(det.input_proj[si][0]), weights=f"weight:{tuple(det.input_proj[si][0].weight.shape)}",
                 inShape=list(feats[si].shape), outShape=list(p_feats[si].shape), params=nparams(det.input_proj[si]),
                 code=f"p{si} = F.conv2d({in_names[si]}, input_proj.{si}.0.weight, bias)",
                 desc=f"P{si+3} 特徴を 256ch に射影（BN 融合済み）。", sameAsStage=True),
        ]

    enc_sc_p = enc_scores[0].sigmoid()  # (300, 80)
    stages["enc_sel"] = pack_vec_stage(
        "enc_sel", "proj", "Top-300 クエリ初期選択", "enc_output + score/bbox → 300q",
        f"model.{head_idx}.enc_output",
        "topk_ind = enc_score_head(enc_output(memory)).max(-1).topk(300)",
        "全 8,400 トークンから物体スコアが高い上位 300 位置を初期クエリ（埋込 256ch + 初期箱 4ch）として選ぶ。",
        enc_sc_p, nparams(det.enc_output) + nparams(det.enc_score_head) + nparams(det.enc_bbox_head),
    )
    stages["enc_sel"]["funcs"] = [
        pack_vec_fn("F.linear", "enc_output (Linear+LN)", "conv", f"model.{head_idx}.enc_output", "Linear(256→256) + LayerNorm", "",
                    p_feats[0], enc_sc_p, nparams(det.enc_output), "enc_mem = enc_output(memory)", "エンコーダ特徴をクエリ選択空間へ射影する。"),
        pack_vec_fn("torch.topk", "Top-300 選択 + 初期箱", "router", f"model.{head_idx}.enc_score_head", "Linear(256→80) + MLP(→4) + topk(300)", "",
                    enc_sc_p, enc_sc_p, nparams(det.enc_score_head) + nparams(det.enc_bbox_head),
                    "scores = enc_score_head(enc_mem); topk(300)", "上位 300 クエリと初期アンカー箱を決定する。", same_as_stage=True),
    ]

    dec_ids = []
    for li, d_out in dec_outs:
        sid = f"dec_{li}"
        dec_ids.append(sid)
        dlayer = det.decoder.layers[li]
        with torch.no_grad():
            sc_l = det.dec_score_head[li](d_out)[0].sigmoid()  # (300, 80)
        n_det_l = int((sc_l.max(1).values >= 0.35).sum())
        layer_p = nparams(dlayer) + nparams(det.dec_bbox_head[li]) + (nparams(det.dec_score_head[li]) if li == 5 else 0)
        stages[sid] = pack_vec_stage(
            sid, "dec", f"Decoder Layer {li} ({n_det_l} 検出)", "SelfAttn → DeformAttn → FFN",
            f"model.{head_idx}.decoder.layers.{li}",
            f"q{li+1} = decoder.layers[{li}](q{li}, refer_bbox, memory)  # (1,300,256)",
            f"第 {li + 1} 段デコーダ層。300 クエリ同士の Self-Attention で重複を抑え、Multi-Scale Deformable Cross-Attention (GridSample) で 3 スケール特徴をサンプリングし箱を反復洗練する（この段の ≥0.35 クエリ数: {n_det_l}）。",
            d_out[0], layer_p,
        )
        stages[sid]["funcs"] = [
            pack_vec_fn("F.multi_head_attention_forward", "Self-Attention (8 heads)", "attention", f"model.{head_idx}.decoder.layers.{li}.self_attn",
                        "MultiheadAttention(256, 8)", "", d_out, d_out, nparams(dlayer.self_attn),
                        "q = norm1(q + self_attn(q + pos, q + pos, q))", "300 個のクエリ間で情報交換し、同一物体への重複割り当てを抑制する。"),
            pack_vec_fn("F.grid_sample", "Deformable Cross-Attn", "attention", f"model.{head_idx}.decoder.layers.{li}.cross_attn",
                        "MSDeformAttn(d=256, lv=3, pts=4)", "", d_out, d_out, nparams(dlayer.cross_attn),
                        "q = norm2(q + cross_attn(q + pos, refer_bbox, memory))", "参照箱周辺の 4 点×3 スケールを双線形補間 (GridSample) でサンプリングする。"),
            pack_vec_fn("F.linear", "FFN (256→1024→256) + Box", "ff", f"model.{head_idx}.decoder.layers.{li}.linear1",
                        "Linear(256→1024→256) + BBox MLP", "", d_out, d_out,
                        nparams(dlayer.linear1) + nparams(dlayer.linear2) + nparams(det.dec_bbox_head[li]),
                        "q = norm3(q + ffn(q)); refer_bbox = sigmoid(bbox_head(q) + inv_sigmoid(refer_bbox))",
                        "FFN でクエリ表現を更新し、残差形式で箱座標を反復洗練する。", same_as_stage=True),
        ]

    classes = {}
    for cid in class_order:
        cls_boxes = [b for b in boxes if b["cls"] == cid]
        classes[str(cid)] = dict(
            id=cid, name=names[cid], maxscore=round(float(cls_max_rt[cid]), 5), count=len(cls_boxes),
            scales=[dict(maxscore=round(float(cls_max_rt[cid]), 5), targetInfo="300 クエリの直接予測結果", cams={})],
        )

    exec_params = (
        nparams(det.input_proj) + nparams(det.enc_output) + nparams(det.enc_score_head) + nparams(det.enc_bbox_head)
        + nparams(det.query_pos_head) + nparams(det.decoder) + nparams(det.dec_bbox_head) + nparams(det.dec_score_head[-1])
    )
    branches = [
        dict(title="PROJ & QUERY INIT", ids=["proj_0", "proj_1", "proj_2", "enc_sel"]),
        dict(title="6-LAYER DEFORMABLE DECODER", ids=dec_ids),
    ]
    stage_order = ["in", "proj_0", "proj_1", "proj_2", "enc_sel", *dec_ids]
    return dict(
        headType="rtdetr", modelId=cfg["id"], title=f"{cfg['title']} RTDETRDecoder",
        parentPage=cfg["out_html"], parentLabel=f"← {cfg['title']} 全体",
        headCls="RTDETRDecoder", regMax=0, outShape=list(raw_out[0].shape),
        inNames=in_names, branches=branches, stageOrder=stage_order, camStages=[],
        source=src_name, orig=[img0.shape[1], img0.shape[0]], version=ultralytics.__version__,
        detectParams=exec_params, image=jpg(img), names={int(k): v for k, v in names.items()},
        scales=[dict(s=0, name="3-Scale → 300 Queries", stride=8, inName="+".join(in_names), role="NMS 不要 Transformer 検出",
                     C_in=256, H=80, W=80, maxscore=round(float(raw_scores.max()), 5), stages=stages)],
        boxes=boxes, cands=cands, classOrder=class_order, classes=classes,
        rtdetr=dict(numQueries=int(pred_q.shape[0]), topQueries=q_list[:20], scoreStats=stats_of(pred_q[:, 4].numpy())),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=SPECIAL_MODELS, required=True)
    ap.add_argument("--no-fuse", action="store_true")
    args = ap.parse_args()
    cfg = MODELS[args.model]
    out_path = REPO_ROOT / cfg["data_dir"] / "special_head_data.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model, img0, img, x, src_name = load_model_and_sample(
        cfg["weights"], imgsz=cfg.get("imgsz", 640), loader=cfg.get("loader")
    )
    model = fuse_for_inference(model, fuse=not args.no_fuse)

    dispatch = {
        "yolov8_cls": extract_classify,
        "yolo26_depth": extract_depth,
        "yolo26_sem": extract_sem,
        "rtdetr_l": extract_rtdetr,
    }
    data = dispatch[args.model](cfg, model, img0, img, x, src_name)
    out_path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(f"{cfg['title']} Head -> {out_path} {out_path.stat().st_size // 1024} KB stages {len(data['stageOrder'])}")


if __name__ == "__main__":
    main()
