"""YOLO-obb（yolov8_obb / yolo11_obb / yolo26_obb）の OBB Head 全中間層＋PyTorch 関数レベル出力を抽出する。

使い方:
  python scripts/extract_obb_head.py --model yolov8_obb
  python scripts/extract_obb_head.py --model yolo11_obb
  python scripts/extract_obb_head.py --model yolo26_obb
"""
import argparse, json, math, pathlib, sys
import numpy as np, torch, ultralytics

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import (
    MODELS, REPO_ROOT, conv_stage_code, decode_obb_detections,
    funcs_conv, funcs_conv2d, funcs_dfl, funcs_direct_box, funcs_obb_angle, funcs_sigmoid,
    fuse_for_inference, jpg, load_model_and_sample, nparams, pack_stage, png_cam, png_gray, r4, run_layers, stats_of,
)

OBB_MODELS = [k for k, v in MODELS.items() if v.get("task") == "obb"]
ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default=None)
ap.add_argument("--model", choices=OBB_MODELS, default="yolo11_obb")
ap.add_argument("--no-fuse", action="store_true", help="model.fuse() を呼ばず、BatchNorm を残したまま抽出する")
args = ap.parse_args()

cfg = MODELS[args.model]
OUT = pathlib.Path(args.out) if args.out else (REPO_ROOT / cfg["data_dir"] / "obb_head_data.json")
OUT.parent.mkdir(parents=True, exist_ok=True)

model, img0, img, x, src_name = load_model_and_sample(cfg["weights"])
model = fuse_for_inference(model, fuse=not args.no_fuse)
names = model.names
det = model.model[-1]
head_idx = len(model.model) - 1
head_cls = type(det).__name__
nc = int(det.nc)
reg_max = int(getattr(det, "reg_max", 16))
has_dw = isinstance(det.cv3[0][0], torch.nn.Sequential)

with torch.no_grad():
    ys = run_layers(model, x)
    feats = [ys[j].detach() for j in det.f]
    pred, scores, angles, cls_max, cands, boxes, class_order = decode_obb_detections(model(x), names, nc=nc)

IN_NAMES = [f"x{j}" for j in det.f]
SCALE_ROLES = ["小さい物体用", "中くらいの物体用", "大きい物体用"]
BOX_IDS = ["cv2_0", "cv2_1", "cv2_2", "dfl"]
CLS_IDS = ["cv3_0_0", "cv3_0_1", "cv3_1_0", "cv3_1_1", "cv3_2", "sig"] if has_dw else ["cv3_0", "cv3_1", "cv3_2", "sig"]
ANG_IDS = ["cv4_0", "cv4_1", "cv4_2", "ang"]
STAGE_ORDER = ["in", *BOX_IDS, *CLS_IDS, *ANG_IDS]

scales_data = []
box_raw_list, cls_raw_list, cls_sig_list, ang_raw_list, ang_dec_list = [], [], [], [], []

with torch.no_grad():
    for s, f in enumerate(feats):
        stride = int(det.stride[s])
        C_in, H, W = f.shape[1], f.shape[2], f.shape[3]
        cv2_m, cv3_m, cv4_m = det.cv2[s], det.cv3[s], det.cv4[s]
        c2_hid = int(cv2_m[0].conv.out_channels)
        c2_out = int(cv2_m[2].out_channels)
        c4_hid = int(cv4_m[0].conv.out_channels)

        b0 = cv2_m[0](f)
        b1 = cv2_m[1](b0)
        b2 = cv2_m[2](b1)
        if reg_max > 1:
            dfl_prob = b2[0].view(4, reg_max, H, W).softmax(dim=1)
            bins = torch.arange(reg_max, dtype=torch.float32).view(1, reg_max, 1, 1)
            dfl_exp = (dfl_prob * bins).sum(dim=1)
        else:
            dfl_exp = b2[0]

        if has_dw:
            c00 = cv3_m[0][0](f)
            c01 = cv3_m[0][1](c00)
            c10 = cv3_m[1][0](c01)
            c11 = cv3_m[1][1](c10)
            c2 = cv3_m[2](c11)
        else:
            c0 = cv3_m[0](f)
            c1 = cv3_m[1](c0)
            c2 = cv3_m[2](c1)
        csig = c2.sigmoid()

        a0 = cv4_m[0](f)
        a1 = cv4_m[1](a0)
        a2 = cv4_m[2](a1)
        adec = (a2.sigmoid() - 0.25) * math.pi  # (1, 1, H, W) rad

        box_raw_list.append(b2[0])
        cls_raw_list.append(c2[0])
        cls_sig_list.append(csig[0])
        ang_raw_list.append(a2[0])
        ang_dec_list.append(adec[0])

        stages = {
            "in": pack_stage(
                "in", "in", f"入力 {IN_NAMES[s]} (P{s+3}/{stride})", f"PAN 出力 · {C_in}ch",
                f"model.{det.f[s]}", f"{IN_NAMES[s]}  # {head_cls} への入力 (1,{C_in},{H},{W})",
                f"Neck (PAN) の L{det.f[s]} から受け取る {SCALE_ROLES[s]}の特徴マップ。Box 枝（cv2.{s}）・Class 枝（cv3.{s}）・Angle 枝（cv4.{s}）の 3 本に分岐する。",
                f, 0,
            ),
            "cv2_0": pack_stage(
                "cv2_0", "box", "cv2.0 · Conv 3×3", f"Conv({C_in}→{c2_hid}, k=3, s=1)",
                f"model.{head_idx}.cv2.{s}.0", conv_stage_code("b0", IN_NAMES[s], f"cv2.{s}.0", cv2_m[0], padding=1),
                f"Box 回帰枝の 1 段目。3×3 畳み込みで {C_in}ch から {c2_hid}ch へ変換し、回転矩形の辺と中心を捉える特徴を作る。",
                b0, nparams(cv2_m[0]),
            ),
            "cv2_1": pack_stage(
                "cv2_1", "box", "cv2.1 · Conv 3×3", f"Conv({c2_hid}→{c2_hid}, k=3, s=1)",
                f"model.{head_idx}.cv2.{s}.1", conv_stage_code("b1", "b0", f"cv2.{s}.1", cv2_m[1], padding=1),
                "Box 回帰枝の 2 段目。受容野を広げながら回転矩形の 4 辺距離予測に向けた空間特徴を洗練する。",
                b1, nparams(cv2_m[1]),
            ),
            "cv2_2": pack_stage(
                "cv2_2", "box", "cv2.2 · Conv2d 1×1", f"Conv2d({c2_hid}→{c2_out}, k=1, bias=True)",
                f"model.{head_idx}.cv2.{s}.2", f"b2 = F.conv2d(b1, cv2.{s}.2.weight, cv2.{s}.2.bias)",
                ("Box 回帰枝の最終 1×1 畳み込み（BN・SiLU なし）。OBB26 は DFL を使わず 4 辺距離 = 4ch を直接出力する。"
                 if reg_max == 1 else
                 f"Box 回帰枝の最終 1×1 畳み込み（BN・SiLU なし）。各マスで「4 辺 × {reg_max} 段階の分布（DFL）= {c2_out}ch」の生ロジットを出力する。"),
                b2, nparams(cv2_m[2]),
            ),
            "dfl": pack_stage(
                "dfl", "box",
                "直接回帰 · 4辺の距離" if reg_max == 1 else "DFL · 4辺の距離",
                "Identity (DFLなし) → 4辺 (l,t,r,b)" if reg_max == 1 else f"softmax({reg_max}) → 期待値 (4ch)",
                f"model.{head_idx}.dfl",
                f"dist = b2  # DFL なしで 4 辺距離 × {stride} で px" if reg_max == 1
                else f"dist = (b2.view(1,4,{reg_max},-1).softmax(2) * arange({reg_max})).sum(2)",
                (f"OBB26 は DFL を廃止し、4ch の直接予測値（×{stride} でピクセル）と角度 θ から回転矩形 (cx, cy, w, h, θ) を構成する。"
                 if reg_max == 1 else
                 f"{c2_out}ch を 4×{reg_max} に並べて softmax を取り、期待値と角度 θ から回転矩形 (cx, cy, w, h, θ) を構成する。"),
                dfl_exp, nparams(det.dfl), mean_mode="mean_raw",
            ),
        }

        if has_dw:
            c3_hid = int(cv3_m[0][1].conv.out_channels)
            stages["cv3_0_0"] = pack_stage(
                "cv3_0_0", "cls", "cv3.0.0 · DWConv 3×3", f"DWConv({C_in}→{C_in}, k=3, g={C_in})",
                f"model.{head_idx}.cv3.{s}.0.0", conv_stage_code("c0", IN_NAMES[s], f"cv3.{s}.0.0", cv3_m[0][0], padding=1, groups=C_in),
                f"Depthwise 分離畳み込みの 1 段目（空間方向）。{C_in} チャンネルごとに独立した 3×3 フィルタを掛ける。",
                c00, nparams(cv3_m[0][0]),
            )
            stages["cv3_0_1"] = pack_stage(
                "cv3_0_1", "cls", "cv3.0.1 · PWConv 1×1", f"Conv({C_in}→{c3_hid}, k=1, s=1)",
                f"model.{head_idx}.cv3.{s}.0.1", conv_stage_code("c1", "c0", f"cv3.{s}.0.1", cv3_m[0][1]),
                f"Depthwise 分離畳み込みの 1 段目（Pointwise 1×1）。{C_in}ch の情報を混合して {c3_hid}ch に変換する。",
                c01, nparams(cv3_m[0][1]),
            )
            stages["cv3_1_0"] = pack_stage(
                "cv3_1_0", "cls", "cv3.1.0 · DWConv 3×3", f"DWConv({c3_hid}→{c3_hid}, k=3, g={c3_hid})",
                f"model.{head_idx}.cv3.{s}.1.0", conv_stage_code("c2", "c1", f"cv3.{s}.1.0", cv3_m[1][0], padding=1, groups=c3_hid),
                f"Depthwise 分離畳み込みの 2 段目（空間方向）。{c3_hid} チャンネルそれぞれに 3×3 フィルタを掛ける。",
                c10, nparams(cv3_m[1][0]),
            )
            stages["cv3_1_1"] = pack_stage(
                "cv3_1_1", "cls", "cv3.1.1 · PWConv 1×1", f"Conv({c3_hid}→{c3_hid}, k=1, s=1)",
                f"model.{head_idx}.cv3.{s}.1.1", conv_stage_code("c3", "c2", f"cv3.{s}.1.1", cv3_m[1][1]),
                "Depthwise 分離畳み込みの 2 段目（Pointwise 1×1）。最終分類の直前特徴を作る。",
                c11, nparams(cv3_m[1][1]),
            )
            c_last_in, c_last_var = c11, "c3"
        else:
            c3_hid = int(cv3_m[0].conv.out_channels)
            stages["cv3_0"] = pack_stage(
                "cv3_0", "cls", "cv3.0 · Conv 3×3", f"Conv({C_in}→{c3_hid}, k=3, s=1)",
                f"model.{head_idx}.cv3.{s}.0", conv_stage_code("c0", IN_NAMES[s], f"cv3.{s}.0", cv3_m[0], padding=1),
                f"Class 分類枝の 1 段目。標準 3×3 畳み込みで {C_in}ch から {c3_hid}ch へ変換する。",
                c0, nparams(cv3_m[0]),
            )
            stages["cv3_1"] = pack_stage(
                "cv3_1", "cls", "cv3.1 · Conv 3×3", f"Conv({c3_hid}→{c3_hid}, k=3, s=1)",
                f"model.{head_idx}.cv3.{s}.1", conv_stage_code("c1", "c0", f"cv3.{s}.1", cv3_m[1], padding=1),
                f"Class 分類枝の 2 段目。標準 3×3 畳み込みで {c3_hid}ch のクラス識別特徴を洗練する。",
                c1, nparams(cv3_m[1]),
            )
            c_last_in, c_last_var = c1, "c1"

        stages["cv3_2"] = pack_stage(
            "cv3_2", "cls", "cv3.2 · Conv2d 1×1", f"Conv2d({c3_hid}→{nc}, k=1, bias=True)",
            f"model.{head_idx}.cv3.{s}.2", f"logits = F.conv2d({c_last_var}, cv3.{s}.2.weight, cv3.{s}.2.bias)",
            f"Class 枝の最終 1×1 畳み込み（BN・SiLU なし）。DOTA {nc} クラスの生ロジットを出力する。",
            c2, nparams(cv3_m[2]), mean_mode="mean_raw",
        )
        stages["sig"] = pack_stage(
            "sig", "cls", f"Sigmoid · {nc}ch 確信度", f"torch.sigmoid(logits) → {nc}ch",
            f"model.{head_idx} (post)", "probs = logits.sigmoid()  # 各クラス 0〜1 の確信度",
            "生ロジットに Sigmoid を適用して 0〜1 のクラス確信度に変換する。",
            csig, 0, mean_mode="max_sqrt",
        )
        stages["cv4_0"] = pack_stage(
            "cv4_0", "angle", "cv4.0 · Conv 3×3", f"Conv({C_in}→{c4_hid}, k=3, s=1)",
            f"model.{head_idx}.cv4.{s}.0", conv_stage_code("a0", IN_NAMES[s], f"cv4.{s}.0", cv4_m[0], padding=1),
            f"Angle（回転角）予測枝の 1 段目。3×3 畳み込みで {C_in}ch から {c4_hid}ch へ変換し、物体の主軸方向・傾きを捉える特徴を作る。",
            a0, nparams(cv4_m[0]),
        )
        stages["cv4_1"] = pack_stage(
            "cv4_1", "angle", "cv4.1 · Conv 3×3", f"Conv({c4_hid}→{c4_hid}, k=3, s=1)",
            f"model.{head_idx}.cv4.{s}.1", conv_stage_code("a1", "a0", f"cv4.{s}.1", cv4_m[1], padding=1),
            "Angle 枝の 2 段目。物体の長辺・短辺の向きを判定する空間特徴をさらに洗練する。",
            a1, nparams(cv4_m[1]),
        )
        stages["cv4_2"] = pack_stage(
            "cv4_2", "angle", "cv4.2 · Conv2d 1×1", f"Conv2d({c4_hid}→1, k=1, bias=True)",
            f"model.{head_idx}.cv4.{s}.2", f"a2 = F.conv2d(a1, cv4.{s}.2.weight, cv4.{s}.2.bias)  # 1ch 角度ロジット",
            "Angle 枝の最終 1×1 畳み込み（BN・SiLU なし）。各マスで回転角 θ の生ロジット 1ch を出力する。",
            a2, nparams(cv4_m[2]), mean_mode="mean_raw",
        )
        stages["ang"] = pack_stage(
            "ang", "angle", "Angle Decode · θ (rad)", "(sigmoid(a2) - 0.25) × π",
            f"model.{head_idx}.angle", "angle = (a2.sigmoid() - 0.25) * math.pi  # [-45°, +135°]",
            "角度ロジットを sigmoid で 0〜1 に圧縮し、[-π/4, 3π/4]（-45°〜+135°）の回転角へ変換する。",
            adec, 0, mean_mode="mean_raw",
        )

        side_names = ["左 (l)", "上 (t)", "右 (r)", "下 (b)"]
        stages["dfl"]["sides"] = [
            dict(name=side_names[k], img=png_gray(dfl_exp[k].numpy(), H), mean=r4(dfl_exp[k].mean()), max=r4(dfl_exp[k].max()))
            for k in range(4)
        ]

        stages["cv2_0"]["funcs"] = funcs_conv(cv2_m[0], f, f"model.{head_idx}.cv2.{s}.0", IN_NAMES[s])
        stages["cv2_1"]["funcs"] = funcs_conv(cv2_m[1], b0, f"model.{head_idx}.cv2.{s}.1", "b0")
        stages["cv2_2"]["funcs"] = funcs_conv2d(cv2_m[2], b1, f"model.{head_idx}.cv2.{s}.2", "b1",
                                                "4ch 直接距離 (l,t,r,b) を出力。" if reg_max == 1 else f"4 辺 × {reg_max} ビンの生ロジットを出力。")
        stages["dfl"]["funcs"] = (funcs_direct_box(b2, stride, head_idx=head_idx) if reg_max == 1
                                  else funcs_dfl(b2, det.dfl, stride, head_idx=head_idx))
        if has_dw:
            stages["cv3_0_0"]["funcs"] = funcs_conv(cv3_m[0][0], f, f"model.{head_idx}.cv3.{s}.0.0", IN_NAMES[s])
            stages["cv3_0_1"]["funcs"] = funcs_conv(cv3_m[0][1], c00, f"model.{head_idx}.cv3.{s}.0.1", "c0")
            stages["cv3_1_0"]["funcs"] = funcs_conv(cv3_m[1][0], c01, f"model.{head_idx}.cv3.{s}.1.0", "c1")
            stages["cv3_1_1"]["funcs"] = funcs_conv(cv3_m[1][1], c10, f"model.{head_idx}.cv3.{s}.1.1", "c2")
        else:
            stages["cv3_0"]["funcs"] = funcs_conv(cv3_m[0], f, f"model.{head_idx}.cv3.{s}.0", IN_NAMES[s])
            stages["cv3_1"]["funcs"] = funcs_conv(cv3_m[1], c0, f"model.{head_idx}.cv3.{s}.1", "c0")
        stages["cv3_2"]["funcs"] = funcs_conv2d(cv3_m[2], c_last_in, f"model.{head_idx}.cv3.{s}.2", c_last_var, f"{nc} クラスの生ロジットを出力。")
        stages["sig"]["funcs"] = funcs_sigmoid(c2, nc, head_idx=head_idx)
        stages["cv4_0"]["funcs"] = funcs_conv(cv4_m[0], f, f"model.{head_idx}.cv4.{s}.0", IN_NAMES[s])
        stages["cv4_1"]["funcs"] = funcs_conv(cv4_m[1], a0, f"model.{head_idx}.cv4.{s}.1", "a0")
        stages["cv4_2"]["funcs"] = funcs_conv2d(cv4_m[2], a1, f"model.{head_idx}.cv4.{s}.2", "a1", "1ch 回転角ロジットを出力。")
        stages["ang"]["funcs"] = funcs_obb_angle(a2, head_idx=head_idx)

        scales_data.append(dict(
            s=s, name=f"P{s+3}/{stride}", stride=stride, inName=IN_NAMES[s], role=SCALE_ROLES[s],
            C_in=C_in, H=H, W=W, maxscore=round(float(csig.max()), 5),
            boxParams=nparams(cv2_m), clsParams=nparams(cv3_m), angParams=nparams(cv4_m),
            stages=stages,
        ))

offs = [0]
for sc in scales_data:
    offs.append(offs[-1] + sc["H"] * sc["W"])


def make_dfl_for_scale(cid, s):
    sc = scales_data[s]
    H, W, stride = sc["H"], sc["W"], sc["stride"]
    sc_map = cls_sig_list[s][cid]
    flat = int(torch.argmax(sc_map))
    gy, gx = divmod(flat, W)
    if reg_max > 1:
        dist = box_raw_list[s][:, gy, gx].view(4, reg_max).softmax(1)
        probs = [[round(float(p), 4) for p in r] for r in dist]
        expect = [round(float((r * torch.arange(reg_max)).sum()), 3) for r in dist]
    else:
        probs = None
        expect = [round(float(v), 3) for v in box_raw_list[s][:, gy, gx]]
    return dict(
        level=s, stride=stride, gx=gx, gy=gy, anchor=offs[s] + flat,
        cls=names[cid], score=round(float(sc_map[gy, gx]), 5), probs=probs, expect=expect,
    )


def make_dfl_global(cid):
    anchor = int(torch.argmax(scores[cid]))
    lv = max(i for i in range(3) if anchor >= offs[i])
    return make_dfl_for_scale(cid, lv)


classes = {}
for rank, cid in enumerate(class_order):
    cam_side = 80 if rank < 10 else 48
    cls_max_v = float(cls_max[cid])
    scale_hi = max(cls_max_v, 1e-5)
    per_scale = []

    for s in range(3):
        sc = scales_data[s]
        H, W = sc["H"], sc["W"]
        fg = feats[s].clone().detach().requires_grad_(True)
        cv2_m, cv3_m, cv4_m = det.cv2[s], det.cv3[s], det.cv4[s]

        # Class branch HiResCAM
        if has_dw:
            c00_g = cv3_m[0][0](fg); c00_g.retain_grad()
            c01_g = cv3_m[0][1](c00_g); c01_g.retain_grad()
            c10_g = cv3_m[1][0](c01_g); c10_g.retain_grad()
            c11_g = cv3_m[1][1](c10_g); c11_g.retain_grad()
            c2_g = cv3_m[2](c11_g)
            cls_pairs = [("in", fg), ("cv3_0_0", c00_g), ("cv3_0_1", c01_g), ("cv3_1_0", c10_g), ("cv3_1_1", c11_g)]
        else:
            c0_g = cv3_m[0](fg); c0_g.retain_grad()
            c1_g = cv3_m[1](c0_g); c1_g.retain_grad()
            c2_g = cv3_m[2](c1_g)
            cls_pairs = [("in", fg), ("cv3_0", c0_g), ("cv3_1", c1_g)]

        logits_c = c2_g[0, cid]
        probs_c = logits_c.sigmoid()
        mask = probs_c > 0.25
        if mask.any():
            target = logits_c[mask].sum()
            target_info = f"確信度 0.25 以上の {int(mask.sum())} マスの生ロジット合計から逆伝播"
        else:
            flat = int(torch.argmax(logits_c))
            gy, gx = divmod(flat, W)
            target = logits_c[gy, gx]
            pv = float(probs_c[gy, gx].detach())
            target_info = f"最大反応マス ({gx}, {gy})（確信度 {pv:.4f}）のロジットから逆伝播"
        model.zero_grad()
        target.backward()

        cams = {}
        for sid, yt in cls_pairs:
            A_t = yt[0].detach(); G_t = yt.grad[0].detach()
            prod = G_t * A_t
            hr = torch.relu(prod.sum(0)).numpy()
            imp = torch.relu(prod).sum(dim=(1, 2)).numpy()
            if float(imp.max()) > 1e-12:
                tot = float(imp.sum()) + 1e-12
                ch_list = []
                for ch_i in np.argsort(-imp)[:6]:
                    ch_i = int(ch_i)
                    if float(imp[ch_i]) <= 1e-12:
                        continue
                    ch_list.append(dict(
                        idx=ch_i, share=round(float(imp[ch_i] / tot), 3),
                        img=png_gray(A_t[ch_i].numpy(), min(H, 64)) if rank < 10 else None,
                    ))
                cams[sid] = dict(cam=png_cam(hr, min(H, cam_side)), ch=ch_list)
            else:
                cams[sid] = dict(cam=None, ch=[])

        # Box & Angle branch HiResCAM from top/masked anchors
        fg_b = feats[s].clone().detach().requires_grad_(True)
        b0_g = cv2_m[0](fg_b); b0_g.retain_grad()
        b1_g = cv2_m[1](b0_g); b1_g.retain_grad()
        b2_g = cv2_m[2](b1_g); b2_g.retain_grad()
        if reg_max > 1:
            dfl_g = (b2_g[0].view(4, reg_max, H, W).softmax(1) * torch.arange(reg_max, dtype=torch.float32).view(1, reg_max, 1, 1)).sum(1)
        else:
            dfl_g = b2_g[0]
        if mask.any():
            b_target = dfl_g[:, mask].sum()
            box_info = f"確信度 0.25 以上の {int(mask.sum())} マスの 4 辺予測距離合計から cv2 枝へ逆伝播"
        else:
            flat = int(torch.argmax(cls_raw_list[s][cid]))
            gy, gx = divmod(flat, W)
            b_target = dfl_g[:, gy, gx].sum()
            box_info = f"最大反応マス ({gx}, {gy}) の 4 辺予測距離から cv2 枝へ逆伝播"
        model.zero_grad()
        b_target.backward()
        for sid, yt in [("cv2_0", b0_g), ("cv2_1", b1_g), ("cv2_2", b2_g)]:
            A_t = yt[0].detach(); G_t = yt.grad[0].detach()
            prod = G_t * A_t
            hr = torch.relu(prod.sum(0)).numpy()
            imp = torch.relu(prod).sum(dim=(1, 2)).numpy()
            if float(imp.max()) > 1e-12:
                tot = float(imp.sum()) + 1e-12
                ch_list = [dict(idx=int(ci), share=round(float(imp[int(ci)] / tot), 3),
                                img=png_gray(A_t[int(ci)].numpy(), min(H, 64)) if rank < 10 else None)
                           for ci in np.argsort(-imp)[:6] if float(imp[int(ci)]) > 1e-12]
                cams[sid] = dict(cam=png_cam(hr, min(H, cam_side)), ch=ch_list)
            else:
                cams[sid] = dict(cam=None, ch=[])

        # Angle branch HiResCAM
        fg_a = feats[s].clone().detach().requires_grad_(True)
        a0_g = cv4_m[0](fg_a); a0_g.retain_grad()
        a1_g = cv4_m[1](a0_g); a1_g.retain_grad()
        a2_g = cv4_m[2](a1_g); a2_g.retain_grad()
        if mask.any():
            a_target = a2_g[0, 0][mask].abs().sum()
            ang_info = f"確信度 0.25 以上の {int(mask.sum())} マスの角度予測から cv4 枝へ逆伝播"
        else:
            flat = int(torch.argmax(cls_raw_list[s][cid]))
            gy, gx = divmod(flat, W)
            a_target = a2_g[0, 0, gy, gx].abs()
            ang_info = f"最大反応マス ({gx}, {gy}) の角度予測から cv4 枝へ逆伝播"
        model.zero_grad()
        a_target.backward()
        for sid, yt in [("cv4_0", a0_g), ("cv4_1", a1_g), ("cv4_2", a2_g)]:
            A_t = yt[0].detach(); G_t = yt.grad[0].detach()
            prod = G_t * A_t
            hr = torch.relu(prod.sum(0)).numpy()
            imp = torch.relu(prod).sum(dim=(1, 2)).numpy()
            if float(imp.max()) > 1e-12:
                tot = float(imp.sum()) + 1e-12
                ch_list = [dict(idx=int(ci), share=round(float(imp[int(ci)] / tot), 3),
                                img=png_gray(A_t[int(ci)].numpy(), min(H, 64)) if rank < 10 else None)
                           for ci in np.argsort(-imp)[:6] if float(imp[int(ci)]) > 1e-12]
                cams[sid] = dict(cam=png_cam(hr, min(H, cam_side)), ch=ch_list)
            else:
                cams[sid] = dict(cam=None, ch=[])

        logit_np = cls_raw_list[s][cid].numpy()
        sig_np = cls_sig_list[s][cid].numpy()
        w_norm = sig_np / (float(sig_np.max()) + 1e-6)
        dfl_exp_s = ((box_raw_list[s].view(4, reg_max, H, W).softmax(1) * torch.arange(reg_max, dtype=torch.float32).view(1, reg_max, 1, 1)).sum(1).numpy()
                     if reg_max > 1 else box_raw_list[s].numpy())
        dfl_sides = [
            dict(name=["左 (l)", "上 (t)", "右 (r)", "下 (b)"][k],
                 img=png_cam(np.maximum(dfl_exp_s[k], 0) * w_norm, min(H, cam_side)))
            for k in range(4)
        ]
        per_scale.append(dict(
            maxscore=round(float(sig_np.max()), 5),
            logitImg=png_gray(logit_np, min(H, cam_side)),
            sigImg=png_cam(sig_np, min(H, cam_side), hi=scale_hi),
            dflCam=png_cam(np.maximum(dfl_exp_s, 0).mean(0) * w_norm, min(H, cam_side)),
            angImg=png_gray(ang_dec_list[s][0].numpy(), min(H, cam_side)),
            logitStats=stats_of(logit_np),
            sigStats=stats_of(sig_np),
            dflSides=dfl_sides,
            dfl=make_dfl_for_scale(cid, s),
            targetInfo=target_info, boxInfo=box_info, angInfo=ang_info,
            cams=cams,
        ))

    classes[str(cid)] = dict(
        id=cid, name=names[cid], maxscore=round(cls_max_v, 5),
        count=sum(1 for b in boxes if b["cls"] == cid),
        dfl=make_dfl_global(cid),
        scales=per_scale,
    )

best_cls = boxes[0]["cls"] if boxes else class_order[0]
data = dict(
    headType="obb",
    modelId=cfg["id"],
    title=f"{cfg['title']} {head_cls} Head",
    parentPage=cfg["out_html"],
    parentLabel=f"← {cfg['title']} 全体",
    headCls=head_cls,
    regMax=reg_max,
    outShape=list(pred.shape),
    inNames=IN_NAMES,
    boxIds=BOX_IDS,
    clsIds=CLS_IDS,
    angIds=ANG_IDS,
    source=src_name,
    orig=[img0.shape[1], img0.shape[0]],
    version=ultralytics.__version__,
    detectParams=nparams(det),
    image=jpg(img),
    names={int(k): v for k, v in names.items()},
    stageOrder=STAGE_ORDER,
    scales=scales_data,
    boxes=boxes,
    cands=cands,
    classOrder=class_order,
    classes=classes,
    dfl=make_dfl_global(best_cls),
    obb=dict(angleStats=stats_of((angles * (180.0 / math.pi)).numpy())),
)

OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
print(f"{cfg['title']} {head_cls} -> {OUT} {OUT.stat().st_size // 1024} KB stages {len(STAGE_ORDER)} classes {len(classes)} boxes {len(boxes)}")
