"""YOLO-pose（yolov8_pose / yolo11_pose / yolo26_pose）の Pose Head 全中間層＋PyTorch 関数レベル出力を抽出する。

使い方:
  python scripts/extract_pose_head.py                      # yolo11_pose → data/pose_head_data.json
  python scripts/extract_pose_head.py --model yolov8_pose  # yolov8_pose → data/yolov8_pose/pose_head_data.json
  python scripts/extract_pose_head.py --model yolo26_pose  # yolo26_pose → data/yolo26_pose/pose_head_data.json
"""
import argparse, json, pathlib, sys
import numpy as np, torch, ultralytics

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import (
    MODELS, REPO_ROOT, decode_detections,
    funcs_conv, funcs_conv2d, funcs_dfl, funcs_direct_box, funcs_kpts_decode, funcs_sigmoid,
    jpg, load_model_and_sample, png_cam, png_gray, run_layers,
)

COCO_KPTS = [
    "鼻", "左目", "右目", "左耳", "右耳", "左肩", "右肩", "左肘", "右肘",
    "左手首", "右手首", "左腰", "右腰", "左膝", "右膝", "左足首", "右足首",
]
COCO_SKELETON = [
    [0, 1], [0, 2], [1, 3], [2, 4], [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
    [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
]

POSE_MODELS = [k for k, v in MODELS.items() if v.get("task") == "pose"]
ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default=None)
ap.add_argument("--model", choices=POSE_MODELS, default="yolo11_pose")
args = ap.parse_args()

cfg = MODELS[args.model]
default_out = (REPO_ROOT / "data" / "pose_head_data.json") if args.model == "yolo11_pose" else (REPO_ROOT / cfg["data_dir"] / "pose_head_data.json")
OUT = pathlib.Path(args.out) if args.out else default_out
OUT.parent.mkdir(parents=True, exist_ok=True)

model, img0, img, x, src_name = load_model_and_sample(cfg["weights"])
names = model.names
det = model.model[-1]
head_idx = len(model.model) - 1
head_cls = type(det).__name__
nc = int(det.nc)
nk_pts, nk_dim = int(det.kpt_shape[0]), int(det.kpt_shape[1])
reg_max = int(getattr(det, "reg_max", 16))
has_dw = isinstance(det.cv3[0][0], torch.nn.Sequential)
is_pose26 = hasattr(det, "cv4_kpts")


def r4(v):
    return float(f"{float(v):.4g}")


def stats_of(a):
    a = np.asarray(a, np.float32)
    h, e = np.histogram(a, 24)
    return dict(min=r4(a.min()), max=r4(a.max()), mean=r4(a.mean()), std=r4(a.std()),
                hist=h.tolist(), range=[r4(e[0]), r4(e[-1])])


def nparams(m):
    return int(sum(p.numel() for p in m.parameters()))


with torch.no_grad():
    ys = run_layers(model, x)
    feats = [ys[j].detach() for j in det.f]
    pred, scores, cls_max, cands, boxes, class_order = decode_detections(model(x), names, nc=nc, keep_extra=True)
    for b in boxes:
        ex = np.asarray(b.pop("_extra"), np.float32).reshape(nk_pts, nk_dim)
        b["kpts"] = [[round(float(p[0]), 1), round(float(p[1]), 1), round(float(p[2]), 3)] for p in ex]

IN_NAMES = [f"x{j}" for j in det.f]
SCALE_ROLES = ["小さい人物用", "中くらいの人物用", "大きい人物用"]
BOX_IDS = ["cv2_0", "cv2_1", "cv2_2", "dfl"]
CLS_IDS = ["cv3_0_0", "cv3_0_1", "cv3_1_0", "cv3_1_1", "cv3_2", "sig"] if has_dw else ["cv3_0", "cv3_1", "cv3_2", "sig"]
POSE_IDS = ["cv4_0", "cv4_1", "cv4_2", "kpt"]
STAGE_ORDER = ["in", *BOX_IDS, *CLS_IDS, *POSE_IDS]

scales_data = []
box_raw_list, cls_raw_list, cls_sig_list, kpt_raw_list, kpt_vis_list = [], [], [], [], []

with torch.no_grad():
    for s, f in enumerate(feats):
        stride = int(det.stride[s])
        C_in, H, W = f.shape[1], f.shape[2], f.shape[3]
        cv2_m, cv3_m, cv4_m = det.cv2[s], det.cv3[s], det.cv4[s]
        cv4_proj = det.cv4_kpts[s] if is_pose26 else cv4_m[2]
        c2_hid = int(cv2_m[0].conv.out_channels)
        c2_out = int(cv2_m[2].out_channels)
        c4_hid = int(cv4_m[0].conv.out_channels)
        nk = int(cv4_proj.out_channels)

        # Box branch
        b0 = cv2_m[0](f)
        b1 = cv2_m[1](b0)
        b2 = cv2_m[2](b1)
        if reg_max > 1:
            dfl_prob = b2[0].view(4, reg_max, H, W).softmax(dim=1)
            bins = torch.arange(reg_max, dtype=torch.float32).view(1, reg_max, 1, 1)
            dfl_exp = (dfl_prob * bins).sum(dim=1)
        else:
            dfl_exp = b2[0]

        # Class branch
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

        # Keypoint branch
        k0 = cv4_m[0](f)
        k1 = cv4_m[1](k0)
        k2 = cv4_proj(k1)
        k_vis = k2[0, 2::nk_dim].sigmoid()

        box_raw_list.append(b2[0])
        cls_raw_list.append(c2[0])
        cls_sig_list.append(csig[0])
        kpt_raw_list.append(k2[0])
        kpt_vis_list.append(k_vis)

        def pack_stage(sid, branch, title, op, path, code, desc, tensor, params, mean_mode="abs"):
            a = tensor[0].numpy() if tensor.ndim == 4 else tensor.numpy()
            C = a.shape[0]
            std = a.reshape(C, -1).std(1)
            top = np.argsort(-std)[:min(8, C)]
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
                f"model.{det.f[s]}", f"{IN_NAMES[s]}  # {head_cls} への入力 (1,{C_in},{H},{W})",
                f"Neck (PAN) の L{det.f[s]} から受け取る {SCALE_ROLES[s]}の特徴マップ。ここから Box 枝（cv2.{s}）・Class 枝（cv3.{s}）・Pose 枝（cv4.{s}）の 3 本に分岐する。",
                f, 0,
            ),
            "cv2_0": pack_stage(
                "cv2_0", "box", "cv2.0 · Conv 3×3", f"Conv({C_in}→{c2_hid}, k=3, s=1)",
                f"model.{head_idx}.cv2.{s}.0", f"b0 = F.silu(F.batch_norm(F.conv2d({IN_NAMES[s]}, cv2.{s}.0.conv.weight, padding=1), cv2.{s}.0.bn))",
                f"Box 回帰枝の 1 段目。3×3 畳み込みで {C_in}ch から {c2_hid}ch へ変換し、人物の輪郭・境界位置を捉える特徴を作る。",
                b0, nparams(cv2_m[0]),
            ),
            "cv2_1": pack_stage(
                "cv2_1", "box", "cv2.1 · Conv 3×3", f"Conv({c2_hid}→{c2_hid}, k=3, s=1)",
                f"model.{head_idx}.cv2.{s}.1", f"b1 = F.silu(F.batch_norm(F.conv2d(b0, cv2.{s}.1.conv.weight, padding=1), cv2.{s}.1.bn))",
                "Box 回帰枝の 2 段目。受容野を広げながら 4 辺の距離予測に向けた空間特徴を洗練する。",
                b1, nparams(cv2_m[1]),
            ),
            "cv2_2": pack_stage(
                "cv2_2", "box", "cv2.2 · Conv2d 1×1", f"Conv2d({c2_hid}→{c2_out}, k=1, bias=True)",
                f"model.{head_idx}.cv2.{s}.2", f"b2 = F.conv2d(b1, cv2.{s}.2.weight, cv2.{s}.2.bias)",
                ("Box 回帰枝の最終 1×1 畳み込み（BN・SiLU なし）。YOLO26 は DFL を使わず 4 辺距離 (l,t,r,b) = 4ch を直接出力する。"
                 if reg_max == 1 else
                 f"Box 回帰枝の最終 1×1 畳み込み（BN・SiLU なし）。各マスで「4 辺 × {reg_max} 段階の分布（DFL）= {c2_out}ch」の生ロジットを出力する。"),
                b2, nparams(cv2_m[2]),
            ),
            "dfl": pack_stage(
                "dfl", "box",
                "直接回帰 · 4辺の距離" if reg_max == 1 else "DFL · 4辺の距離",
                "Identity (DFLなし) → 4辺 (l,t,r,b)" if reg_max == 1 else f"softmax({reg_max}) → 期待値 (4ch)",
                f"model.{head_idx}.dfl",
                f"dist = b2  # DFL なしで 4 辺距離 (l,t,r,b) × {stride} で px" if reg_max == 1
                else f"dist = (b2.view(1,4,{reg_max},-1).softmax(2) * arange({reg_max})).sum(2)  # 左・上・右・下",
                (f"YOLO26 は DFL を廃止し、4ch の直接予測値（×{stride} でピクセル）をそのままアンカー中心からの 4 辺距離として箱に変換する。"
                 if reg_max == 1 else
                 f"{c2_out}ch を 4×{reg_max} に並べて softmax を取り、期待値で 4 辺距離（×{stride} でピクセル）に変換する。"),
                dfl_exp, nparams(det.dfl), mean_mode="mean_raw",
            ),
        }

        if has_dw:
            c3_hid = int(cv3_m[0][1].conv.out_channels)
            stages["cv3_0_0"] = pack_stage(
                "cv3_0_0", "cls", "cv3.0.0 · DWConv 3×3", f"DWConv({C_in}→{C_in}, k=3, g={C_in})",
                f"model.{head_idx}.cv3.{s}.0.0", f"c0 = F.silu(F.batch_norm(F.conv2d({IN_NAMES[s]}, cv3.{s}.0.0.conv.weight, padding=1, groups={C_in}), cv3.{s}.0.0.bn))",
                f"Depthwise 分離畳み込みの 1 段目（空間方向）。{C_in} チャンネルごとに独立した 3×3 フィルタを掛ける。",
                c00, nparams(cv3_m[0][0]),
            )
            stages["cv3_0_1"] = pack_stage(
                "cv3_0_1", "cls", "cv3.0.1 · PWConv 1×1", f"Conv({C_in}→{c3_hid}, k=1, s=1)",
                f"model.{head_idx}.cv3.{s}.0.1", f"c1 = F.silu(F.batch_norm(F.conv2d(c0, cv3.{s}.0.1.conv.weight), cv3.{s}.0.1.bn))",
                f"Depthwise 分離畳み込みの 1 段目（Pointwise 1×1）。{C_in}ch の情報を混合して {c3_hid}ch に変換する。",
                c01, nparams(cv3_m[0][1]),
            )
            stages["cv3_1_0"] = pack_stage(
                "cv3_1_0", "cls", "cv3.1.0 · DWConv 3×3", f"DWConv({c3_hid}→{c3_hid}, k=3, g={c3_hid})",
                f"model.{head_idx}.cv3.{s}.1.0", f"c2 = F.silu(F.batch_norm(F.conv2d(c1, cv3.{s}.1.0.conv.weight, padding=1, groups={c3_hid}), cv3.{s}.1.0.bn))",
                f"Depthwise 分離畳み込みの 2 段目（空間方向）。{c3_hid} チャンネルそれぞれに 3×3 フィルタを掛ける。",
                c10, nparams(cv3_m[1][0]),
            )
            stages["cv3_1_1"] = pack_stage(
                "cv3_1_1", "cls", "cv3.1.1 · PWConv 1×1", f"Conv({c3_hid}→{c3_hid}, k=1, s=1)",
                f"model.{head_idx}.cv3.{s}.1.1", f"c3 = F.silu(F.batch_norm(F.conv2d(c2, cv3.{s}.1.1.conv.weight), cv3.{s}.1.1.bn))",
                f"Depthwise 分離畳み込みの 2 段目（Pointwise 1×1）。人物検出（person）の最終判定に向けた {c3_hid}ch 特徴をまとめる。",
                c11, nparams(cv3_m[1][1]),
            )
            c_last_in, c_last_var = c11, "c3"
        else:
            c3_hid = int(cv3_m[0].conv.out_channels)
            stages["cv3_0"] = pack_stage(
                "cv3_0", "cls", "cv3.0 · Conv 3×3", f"Conv({C_in}→{c3_hid}, k=3, s=1)",
                f"model.{head_idx}.cv3.{s}.0", f"c0 = F.silu(F.batch_norm(F.conv2d({IN_NAMES[s]}, cv3.{s}.0.conv.weight, padding=1), cv3.{s}.0.bn))",
                f"Class 分類枝の 1 段目。標準 3×3 畳み込みで {C_in}ch から {c3_hid}ch へ変換する。",
                c0, nparams(cv3_m[0]),
            )
            stages["cv3_1"] = pack_stage(
                "cv3_1", "cls", "cv3.1 · Conv 3×3", f"Conv({c3_hid}→{c3_hid}, k=3, s=1)",
                f"model.{head_idx}.cv3.{s}.1", f"c1 = F.silu(F.batch_norm(F.conv2d(c0, cv3.{s}.1.conv.weight, padding=1), cv3.{s}.1.bn))",
                f"Class 分類枝の 2 段目。人物検出（person）に向けた {c3_hid}ch 特徴を洗練する。",
                c1, nparams(cv3_m[1]),
            )
            c_last_in, c_last_var = c1, "c1"

        stages["cv3_2"] = pack_stage(
            "cv3_2", "cls", "cv3.2 · Conv2d 1×1", f"Conv2d({c3_hid}→1, k=1, bias=True)",
            f"model.{head_idx}.cv3.{s}.2", f"logits = F.conv2d({c_last_var}, cv3.{s}.2.weight, cv3.{s}.2.bias)",
            "Class 枝の最終 1×1 畳み込み（BN・SiLU なし）。Pose モデルは人物専用（nc=1）のため 1ch の person 生ロジットを出力する。",
            c2, nparams(cv3_m[2]), mean_mode="mean_raw",
        )
        stages["sig"] = pack_stage(
            "sig", "cls", "Sigmoid · person 確信度", "torch.sigmoid(logits) → 1ch",
            f"model.{head_idx} (post)", "probs = logits.sigmoid()  # person 確信度 (0〜1)",
            "person 生ロジットに Sigmoid を適用して 0〜1 の人物確信度に変換する（0.25 以上が NMS 候補）。",
            csig, 0, mean_mode="max_sqrt",
        )
        proj_path = f"model.{head_idx}.cv4_kpts.{s}" if is_pose26 else f"model.{head_idx}.cv4.{s}.2"
        proj_title = "cv4_kpts · Conv2d 1×1" if is_pose26 else "cv4.2 · Conv2d 1×1"
        stages["cv4_0"] = pack_stage(
            "cv4_0", "pose", "cv4.0 · Conv 3×3", f"Conv({C_in}→{c4_hid}, k=3, s=1)",
            f"model.{head_idx}.cv4.{s}.0", f"k0 = F.silu(F.batch_norm(F.conv2d({IN_NAMES[s]}, cv4.{s}.0.conv.weight, padding=1), cv4.{s}.0.bn))",
            f"Pose（キーポイント）枝の 1 段目。3×3 畳み込みで {C_in}ch から {c4_hid}ch へ変換し、顔・肩・腕・脚など各部位の位置手がかりを抽出する"
            + ("（Pose26 は RLE 不確実性学習と共有するため 85ch 幅）。" if is_pose26 else "。"),
            k0, nparams(cv4_m[0]),
        )
        stages["cv4_1"] = pack_stage(
            "cv4_1", "pose", "cv4.1 · Conv 3×3", f"Conv({c4_hid}→{c4_hid}, k=3, s=1)",
            f"model.{head_idx}.cv4.{s}.1", f"k1 = F.silu(F.batch_norm(F.conv2d(k0, cv4.{s}.1.conv.weight, padding=1), cv4.{s}.1.bn))",
            f"Pose 枝の 2 段目。受容野を広げ、人物中心のアンカーから離れた手首・足首などの相対位置を推定できる特徴を作る。",
            k1, nparams(cv4_m[1]),
        )
        stages["cv4_2"] = pack_stage(
            "cv4_2", "pose", proj_title, f"Conv2d({c4_hid}→{nk}, k=1, bias=True)",
            proj_path, f"k2 = F.conv2d(k1, {'cv4_kpts' if is_pose26 else 'cv4'}.{s}.weight, bias)  # 17×(dx, dy, vis_logit)",
            "Pose 枝の最終 1×1 畳み込み（BN・SiLU なし）。各マスで COCO 17 関節 × 3（x オフセット, y オフセット, 可視性ロジット）= 51ch を出力する。",
            k2, nparams(cv4_proj),
        )
        stages["kpt"] = pack_stage(
            "kpt", "pose", "Kpts Decode · 17 関節",
            "(dx,dy)+anchor → 座標 · sig(vis)" if is_pose26 else "(dx,dy)*2+anchor → 座標 · sig(vis)",
            f"model.{head_idx}.kpts_decode",
            f"xy = (k2[:,0:2] + anchor) * {stride}; vis = k2[:,2].sigmoid()" if is_pose26
            else f"xy = (k2[:,0:2]*2 + anchor - 0.5) * {stride}; vis = k2[:,2].sigmoid()",
            (f"YOLO26 Pose26 のデコード。51ch を 17×3 に解釈し、座標は (dx, dy) + アンカー中心を {stride} 倍して画像座標へ、可視性は Sigmoid で 0〜1 に変換する。"
             if is_pose26 else
             f"51ch を 17×3 に解釈し、座標は (オフセット×2 + アンカー - 0.5) × {stride} で画像座標に変換、可視性は Sigmoid で 0〜1 の信頼度に変換する。"),
            k_vis, 0, mean_mode="max_sqrt",
        )

        side_names = ["左 (l)", "上 (t)", "右 (r)", "下 (b)"]
        stages["dfl"]["sides"] = [
            dict(name=side_names[k], img=png_gray(dfl_exp[k].numpy(), H),
                 mean=r4(dfl_exp[k].mean()), max=r4(dfl_exp[k].max()))
            for k in range(4)
        ]
        p_np = csig[0, 0].numpy()
        p_wt = np.where(p_np > 0.25, 1.0, p_np / (float(p_np.max()) + 1e-8))
        stages["kpt"]["kptMaps"] = [
            dict(
                id=k, name=COCO_KPTS[k],
                img=png_cam((k_vis[k].numpy() * p_wt), min(H, 48), hi=1.0),
                rawImg=png_cam(k_vis[k].numpy(), min(H, 48), hi=1.0),
                maxscore=round(float(k_vis[k].max()), 4),
                mean=r4(k_vis[k].mean()),
            )
            for k in range(nk_pts)
        ]

        stages["cv2_0"]["funcs"] = funcs_conv(cv2_m[0], f, f"model.{head_idx}.cv2.{s}.0", IN_NAMES[s])
        stages["cv2_1"]["funcs"] = funcs_conv(cv2_m[1], b0, f"model.{head_idx}.cv2.{s}.1", "b0")
        stages["cv2_2"]["funcs"] = funcs_conv2d(
            cv2_m[2], b1, f"model.{head_idx}.cv2.{s}.2", "b1",
            "4 辺の距離 (l,t,r,b) を直接出力する。" if reg_max == 1 else f"{c2_out}ch (4辺×{reg_max}ビン) の生ロジットを出力する。",
        )
        stages["dfl"]["funcs"] = funcs_direct_box(b2, stride, head_idx) if reg_max == 1 else funcs_dfl(b2, det.dfl, stride, head_idx)
        if has_dw:
            stages["cv3_0_0"]["funcs"] = funcs_conv(cv3_m[0][0], f, f"model.{head_idx}.cv3.{s}.0.0", IN_NAMES[s])
            stages["cv3_0_1"]["funcs"] = funcs_conv(cv3_m[0][1], c00, f"model.{head_idx}.cv3.{s}.0.1", "c0")
            stages["cv3_1_0"]["funcs"] = funcs_conv(cv3_m[1][0], c01, f"model.{head_idx}.cv3.{s}.1.0", "c1")
            stages["cv3_1_1"]["funcs"] = funcs_conv(cv3_m[1][1], c10, f"model.{head_idx}.cv3.{s}.1.1", "c2")
        else:
            stages["cv3_0"]["funcs"] = funcs_conv(cv3_m[0], f, f"model.{head_idx}.cv3.{s}.0", IN_NAMES[s])
            stages["cv3_1"]["funcs"] = funcs_conv(cv3_m[1], c0, f"model.{head_idx}.cv3.{s}.1", "c0")
        stages["cv3_2"]["funcs"] = funcs_conv2d(cv3_m[2], c_last_in, f"model.{head_idx}.cv3.{s}.2", c_last_var, "person 1ch 生ロジットを出力する。")
        stages["sig"]["funcs"] = funcs_sigmoid(c2, nc, head_idx)
        stages["cv4_0"]["funcs"] = funcs_conv(cv4_m[0], f, f"model.{head_idx}.cv4.{s}.0", IN_NAMES[s])
        stages["cv4_1"]["funcs"] = funcs_conv(cv4_m[1], k0, f"model.{head_idx}.cv4.{s}.1", "k0")
        stages["cv4_2"]["funcs"] = funcs_conv2d(cv4_proj, k1, proj_path, "k1", "COCO 17 関節 × 3 = 51ch 生出力を出す。")
        stages["kpt"]["funcs"] = funcs_kpts_decode(k2, stride, head_idx=head_idx, direct_offset=is_pose26)

        kpt_params = int(nparams(cv4_m) + (nparams(cv4_proj) if is_pose26 else 0))
        scales_data.append(dict(
            s=s, name=f"P{s+3}/{stride}", role=SCALE_ROLES[s], inName=IN_NAMES[s],
            stride=stride, C_in=int(C_in), H=int(H), W=int(W),
            maxscore=round(float(csig[0].max()), 5),
            boxParams=int(nparams(cv2_m)), clsParams=int(nparams(cv3_m)), kptParams=kpt_params,
            stages=stages,
        ))

offs = [0]
for sc in scales_data:
    offs.append(offs[-1] + sc["H"] * sc["W"])


def make_dfl_for_scale(s):
    sc_map = cls_sig_list[s][0]
    H, W = sc_map.shape
    idx = int(torch.argmax(sc_map))
    gy, gx = divmod(idx, W)
    if reg_max > 1:
        dist = box_raw_list[s][:, gy, gx].view(4, reg_max).softmax(1)
        probs = [[round(float(p), 4) for p in r] for r in dist]
        expect = [round(float((r * torch.arange(reg_max)).sum()), 3) for r in dist]
    else:
        probs = None
        expect = [round(float(v), 3) for v in box_raw_list[s][:, gy, gx]]
    return dict(
        level=s, stride=scales_data[s]["stride"], gx=gx, gy=gy,
        cls=names[0], score=round(float(sc_map[gy, gx]), 5),
        probs=probs, expect=expect,
    )


def make_dfl_global():
    anchor = int(torch.argmax(scores[0]))
    lv = max(i for i in range(3) if anchor >= offs[i])
    return make_dfl_for_scale(lv)


bins_dfl = torch.arange(reg_max, dtype=torch.float32).view(1, reg_max, 1, 1) if reg_max > 1 else None

person_cams_by_scale = []
for s in range(3):
    H = scales_data[s]["H"]
    stride = scales_data[s]["stride"]
    cam_side = min(H, 64)
    ch_side = min(H, 64)
    cams = {}

    fg = feats[s].clone().requires_grad_(True)
    cv3_m = det.cv3[s]
    if has_dw:
        c00 = cv3_m[0][0](fg); c00.retain_grad()
        c01 = cv3_m[0][1](c00); c01.retain_grad()
        c10 = cv3_m[1][0](c01); c10.retain_grad()
        c11 = cv3_m[1][1](c10); c11.retain_grad()
        c2 = cv3_m[2](c11)
        cv3_pairs = [("cv3_0_0", c00), ("cv3_0_1", c01), ("cv3_1_0", c10), ("cv3_1_1", c11)]
    else:
        c0 = cv3_m[0](fg); c0.retain_grad()
        c1 = cv3_m[1](c0); c1.retain_grad()
        c2 = cv3_m[2](c1)
        cv3_pairs = [("cv3_0", c0), ("cv3_1", c1)]
    logits_c = c2[0, 0]
    probs_c = logits_c.sigmoid()
    mask = probs_c > 0.25
    if mask.any():
        target = logits_c[mask].sum()
        tinfo = f"P{s+3}/{stride} の person 確信度 0.25 以上 {int(mask.sum())} マスのロジット合計から cv3 内を逆伝播"
    else:
        flat_idx = int(torch.argmax(logits_c))
        gy, gx = divmod(flat_idx, H)
        target = logits_c[gy, gx]
        tinfo = f"P{s+3}/{stride} の最大反応マス ({gx},{gy}) の person ロジットから cv3 内を逆伝播"
    target.backward()

    for sid, tens in cv3_pairs:
        A_t, G_t = tens[0].detach(), tens.grad[0].detach()
        prod = G_t * A_t
        hr = torch.relu(prod.sum(0)).numpy()
        pos_prod = torch.relu(prod)
        imp = pos_prod.sum(dim=(1, 2)).numpy()
        if float(imp.max()) > 1e-12:
            tot = float(imp.sum()) + 1e-12
            ch_list = [dict(idx=int(c), share=round(float(imp[int(c)] / tot), 3), img=png_cam(pos_prod[int(c)].numpy(), ch_side))
                       for c in np.argsort(-imp)[:6] if float(imp[int(c)]) > 1e-12]
            cams[sid] = dict(cam=png_cam(hr, cam_side), ch=ch_list)
        else:
            cams[sid] = dict(cam=None, ch=[])

    fg_b = feats[s].clone().requires_grad_(True)
    cv2_m = det.cv2[s]
    b0 = cv2_m[0](fg_b); b0.retain_grad()
    b1 = cv2_m[1](b0); b1.retain_grad()
    b2 = cv2_m[2](b1); b2.retain_grad()
    if reg_max > 1:
        dfl_exp_g = (b2[0].view(4, reg_max, H, H).softmax(dim=1) * bins_dfl).sum(dim=1)
    else:
        dfl_exp_g = b2[0]
    probs_det = probs_c.detach()
    mask_b = probs_det > 0.25
    dist_lbl = "直接 4 辺距離" if reg_max == 1 else "DFL 4 辺距離"
    if mask_b.any():
        b_target = (dfl_exp_g[:, mask_b] * probs_det[mask_b]).sum()
        binfo = f"P{s+3}/{stride} の person 検出 {int(mask_b.sum())} マスの {dist_lbl}から cv2 内を逆伝播"
    else:
        flat_idx = int(torch.argmax(probs_det))
        gy, gx = divmod(flat_idx, H)
        b_target = dfl_exp_g[:, gy, gx].sum()
        binfo = f"P{s+3}/{stride} の person 最大反応マス ({gx},{gy}) の {dist_lbl}から cv2 内を逆伝播"
    b_target.backward()

    for sid, tens in [("cv2_0", b0), ("cv2_1", b1), ("cv2_2", b2)]:
        A_t, G_t = tens[0].detach(), tens.grad[0].detach()
        abs_prod = (G_t * A_t).abs()
        hr = abs_prod.sum(0).numpy()
        imp = abs_prod.sum(dim=(1, 2)).numpy()
        if float(imp.max()) > 1e-12:
            tot = float(imp.sum()) + 1e-12
            ch_list = [dict(idx=int(c), share=round(float(imp[int(c)] / tot), 3), img=png_cam(abs_prod[int(c)].numpy(), ch_side))
                       for c in np.argsort(-imp)[:6] if float(imp[int(c)]) > 1e-12]
            cams[sid] = dict(cam=png_cam(hr, cam_side), ch=ch_list)
        else:
            cams[sid] = dict(cam=None, ch=[])

    dfl_np = dfl_exp_g.detach().numpy()
    pr_np = probs_det.numpy()
    pmax = float(pr_np.max())
    w_cls = np.where(pr_np > 0.25, pr_np / (pmax + 1e-8), 0.0) if mask_b.any() else (pr_np / (pmax + 1e-8)) ** 4
    person_cams_by_scale.append(dict(
        cams=cams, targetInfo=tinfo, boxInfo=binfo,
        maxscore=round(pmax, 5),
        logitImg=png_gray(logits_c.detach().numpy(), H),
        logitStats=stats_of(logits_c.detach().numpy()),
        sigImg=png_cam(pr_np, H, hi=max(float(cls_max[0]), 1e-5)),
        sigStats=stats_of(pr_np),
        dflCam=png_cam(np.abs(dfl_np).mean(0) * w_cls, cam_side),
        dflSides=[dict(name=scales_data[s]["stages"]["dfl"]["sides"][k]["name"], img=png_cam(np.maximum(dfl_np[k], 0.0) * w_cls, min(H, 48))) for k in range(4)],
        dfl=make_dfl_for_scale(s),
    ))

kpt_max_scores = [max((b["kpts"][kid][2] for b in boxes), default=0.0) for kid in range(nk_pts)]
kpt_order = sorted(range(nk_pts), key=lambda k: -kpt_max_scores[k])
keypoints = {}
for kid in range(nk_pts):
    per_scale = []
    det_cnt = sum(1 for b in boxes if b["kpts"][kid][2] >= 0.25)
    for s in range(3):
        H = scales_data[s]["H"]
        stride = scales_data[s]["stride"]
        cam_side = min(H, 64)
        ch_side = min(H, 64)
        probs_p = cls_sig_list[s][0]
        mask_p = probs_p > 0.25

        fg_k = feats[s].clone().requires_grad_(True)
        cv4_m = det.cv4[s]
        cv4_proj = det.cv4_kpts[s] if is_pose26 else cv4_m[2]
        k0 = cv4_m[0](fg_k); k0.retain_grad()
        k1 = cv4_m[1](k0); k1.retain_grad()
        k2 = cv4_proj(k1); k2.retain_grad()
        dx_m = k2[0, kid * nk_dim]
        dy_m = k2[0, kid * nk_dim + 1]
        vis_l = k2[0, kid * nk_dim + 2]
        vis_p = vis_l.sigmoid()

        if mask_p.any():
            k_target = (vis_l[mask_p] * probs_p[mask_p]).sum()
            kinfo = f"P{s+3}/{stride} の person 検出 {int(mask_p.sum())} マスにおける「{COCO_KPTS[kid]}」可視ロジットから cv4 内を逆伝播"
        else:
            flat_idx = int(torch.argmax(probs_p))
            gy, gx = divmod(flat_idx, H)
            k_target = vis_l[gy, gx]
            kinfo = f"P{s+3}/{stride} の person 最大反応マス ({gx},{gy}) における「{COCO_KPTS[kid]}」可視ロジットから cv4 内を逆伝播"
        k_target.backward()

        cams = dict(person_cams_by_scale[s]["cams"])
        for sid, tens in [("in", fg_k), ("cv4_0", k0), ("cv4_1", k1), ("cv4_2", k2)]:
            A_t, G_t = tens[0].detach(), tens.grad[0].detach()
            if sid == "cv4_2":
                prod = (G_t * A_t).abs()
                hr = prod.sum(0).numpy()
                imp = prod.sum(dim=(1, 2)).numpy()
                map_t = prod
            else:
                prod = G_t * A_t
                hr = torch.relu(prod.sum(0)).numpy()
                map_t = torch.relu(prod)
                imp = map_t.sum(dim=(1, 2)).numpy()
            if float(imp.max()) > 1e-12:
                tot = float(imp.sum()) + 1e-12
                ch_list = [dict(idx=int(c), share=round(float(imp[int(c)] / tot), 3), img=png_cam(map_t[int(c)].numpy(), ch_side))
                           for c in np.argsort(-imp)[:6] if float(imp[int(c)]) > 1e-12]
                cams[sid] = dict(cam=png_cam(hr, cam_side), ch=ch_list)
            else:
                cams[sid] = dict(cam=None, ch=[])

        vis_np = vis_p.detach().numpy()
        p_np = probs_p.numpy()
        p_wt = np.where(p_np > 0.25, 1.0, p_np / (float(p_np.max()) + 1e-8))
        per_scale.append(dict(
            **{k: v for k, v in person_cams_by_scale[s].items() if k != "cams"},
            cams=cams,
            kptInfo=kinfo,
            kptMaxVis=round(float(vis_np.max()), 4),
            dxImg=png_gray(dx_m.detach().numpy(), H),
            dyImg=png_gray(dy_m.detach().numpy(), H),
            visLogitImg=png_gray(vis_l.detach().numpy(), H),
            visLogitStats=stats_of(vis_l.detach().numpy()),
            visProbImg=png_cam(vis_np * p_wt, H, hi=1.0),
            visRawProbImg=png_cam(vis_np, H, hi=1.0),
            visProbStats=stats_of(vis_np),
        ))

    keypoints[str(kid)] = dict(
        id=kid, name=COCO_KPTS[kid],
        maxscore=round(float(kpt_max_scores[kid]), 5),
        count=det_cnt,
        dfl=make_dfl_global(),
        scales=per_scale,
    )

data = dict(
    modelId=cfg["id"],
    headType="pose",
    headCls=head_cls,
    title=f"{cfg['title']} {head_cls} Head",
    parentPage=cfg["out_html"],
    parentLabel=f"← {cfg['title']} 全体",
    headIdx=head_idx,
    regMax=reg_max,
    isPose26=is_pose26,
    inNames=IN_NAMES,
    boxIds=BOX_IDS,
    clsIds=CLS_IDS,
    outShape=list(pred.shape),
    source=src_name, orig=[img0.shape[1], img0.shape[0]], version=ultralytics.__version__,
    detectParams=int(nparams(det)), image=jpg(img),
    names={int(k): v for k, v in names.items()},
    pose=dict(kptShape=[nk_pts, nk_dim], kptNames=COCO_KPTS, skeleton=COCO_SKELETON),
    stageOrder=STAGE_ORDER, scales=scales_data,
    candidates=len(cands), cands=cands, boxes=boxes,
    dfl=make_dfl_global(),
    classOrder=kpt_order,
    classes=keypoints,
    pickerNames={k: COCO_KPTS[k] for k in range(nk_pts)},
)
json.dump(data, open(OUT, "w"), separators=(",", ":"))
print(cfg["title"], head_cls, "->", OUT, OUT.stat().st_size // 1024, "KB", "stages", len(STAGE_ORDER), "kpts", len(keypoints), "boxes", len(boxes))
