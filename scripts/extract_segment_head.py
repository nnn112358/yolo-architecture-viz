"""YOLO-seg（yolov8_seg / yolo11_seg / yolo26_seg）の Segment Head 全中間層＋PyTorch 関数レベル出力を抽出する。

使い方:
  python scripts/extract_segment_head.py                     # yolo11_seg → data/segment_head_data.json
  python scripts/extract_segment_head.py --model yolov8_seg  # yolov8_seg → data/yolov8_seg/segment_head_data.json
  python scripts/extract_segment_head.py --model yolo26_seg  # yolo26_seg → data/yolo26_seg/segment_head_data.json
"""
import argparse, json, pathlib, sys
import cv2, numpy as np, torch, torch.nn.functional as F, ultralytics

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import (
    MODELS, REPO_ROOT, b64, decode_detections,
    funcs_conv, funcs_conv2d, funcs_convt, funcs_dfl, funcs_direct_box, funcs_sigmoid,
    jpg, load_model_and_sample, png_cam, png_gray, run_layers,
)

SEG_MODELS = [k for k, v in MODELS.items() if v.get("task") == "seg"]
ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default=None)
ap.add_argument("--model", choices=SEG_MODELS, default="yolo11_seg")
args = ap.parse_args()

cfg = MODELS[args.model]
default_out = (REPO_ROOT / "data" / "segment_head_data.json") if args.model == "yolo11_seg" else (REPO_ROOT / cfg["data_dir"] / "segment_head_data.json")
OUT = pathlib.Path(args.out) if args.out else default_out
OUT.parent.mkdir(parents=True, exist_ok=True)

model, img0, img, x, src_name = load_model_and_sample(cfg["weights"])
names = model.names
det = model.model[-1]
head_idx = len(model.model) - 1
head_cls = type(det).__name__
nc = int(det.nc)
nm = int(det.nm)
reg_max = int(getattr(det, "reg_max", 16))
has_dw = isinstance(det.cv3[0][0], torch.nn.Sequential)
is_proto26 = hasattr(det.proto, "feat_refine")


def r4(v):
    return float(f"{float(v):.4g}")


def stats_of(a):
    a = np.asarray(a, np.float32)
    h, e = np.histogram(a, 24)
    return dict(min=r4(a.min()), max=r4(a.max()), mean=r4(a.mean()), std=r4(a.std()),
                hist=h.tolist(), range=[r4(e[0]), r4(e[-1])])


def nparams(m):
    return int(sum(p.numel() for p in m.parameters()))


def pack_stage(sid, branch, title, op, path, code, desc, tensor, params, mean_mode="abs"):
    a = tensor[0].numpy() if tensor.ndim == 4 else tensor.numpy()
    C, H, W = a.shape[0], a.shape[1], a.shape[2]
    std = a.reshape(C, -1).std(1)
    top = np.argsort(-std)[:min(8, C)]
    ch_pool = {str(int(c)): png_gray(a[int(c)], min(H, 80)) for c in top}
    if mean_mode == "max_sqrt":
        m_img = png_gray(a.max(0) ** 0.5, min(H, 96))
    elif mean_mode == "mean_raw":
        m_img = png_gray(a.mean(0), min(H, 96))
    else:
        m_img = png_gray(np.abs(a).mean(0), min(H, 96))
    return dict(
        id=sid, branch=branch, title=title, op=op, path=path, code=code, desc=desc,
        C=int(C), H=int(H), W=int(W), params=int(params),
        mean=m_img, ch=[dict(idx=int(c)) for c in top], chPool=ch_pool,
        stats=stats_of(a),
    )


def run_proto_steps(pr, feats_in):
    if is_proto26:
        feat = feats_in[0]
        for i, fr in enumerate(pr.feat_refine):
            feat = feat + F.interpolate(fr(feats_in[i + 1]), scale_factor=2 ** (i + 1), mode="nearest")
        p_fuse = pr.feat_fuse(feat)
        p_cv1 = pr.cv1(p_fuse)
    else:
        feat, p_fuse = None, None
        p_cv1 = pr.cv1(feats_in[0])
    p_up = pr.upsample(p_cv1)
    p_cv2 = pr.cv2(p_up)
    p_cv3 = pr.cv3(p_cv2)
    return feat, p_fuse, p_cv1, p_up, p_cv2, p_cv3


with torch.no_grad():
    ys = run_layers(model, x)
    feats = [ys[j].detach() for j in det.f]
    raw_out = model(x)
    pred, scores, cls_max, cands, boxes, class_order = decode_detections(raw_out, names, nc=nc, keep_extra=True)

    pr = det.proto
    feat_ms, p_fuse, p_cv1, p_up, p_cv2, p_cv3 = run_proto_steps(pr, feats)
    proto_np = p_cv3[0].numpy()
    PH, PW = proto_np.shape[1], proto_np.shape[2]
    for b in boxes:
        mc = np.asarray(b.pop("_extra"), np.float32)
        logits = np.tensordot(mc, proto_np, axes=([0], [0]))
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
        x1, y1, x2, y2 = [v * PW / 640.0 for v in b["xyxy"]]
        yy, xx = np.ogrid[:PH, :PW]
        crop = (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)
        mask_u8 = ((prob > 0.5) & crop).astype(np.uint8) * 255
        b["mask"] = b64(cv2.imencode(".png", mask_u8)[1].tobytes(), "image/png")
        b["mc"] = [round(float(v), 3) for v in mc]

    c_proto_in = int(pr.cv1.conv.in_channels)
    c_proto_mid = int(pr.cv1.conv.out_channels)
    proto_stages = {}
    if is_proto26:
        c0_ch = int(pr.feat_fuse.conv.in_channels)
        proto_stages["proto_fuse"] = pack_stage(
            "proto_fuse", "proto", "proto.fuse · P3+P4+P5", f"Refine+Fuse({c0_ch}→{c_proto_in}, k=3)",
            f"model.{head_idx}.proto.feat_fuse",
            "feat = x16 + up2(refine0(x19)) + up4(refine1(x22)); pf = feat_fuse(feat)",
            "YOLO26 Proto26 固有のマルチスケール融合。P4 (x19) を 2 倍、P5 (x22) を 4 倍に拡大して P3 (x16) に足し合わせ、3×3 Conv で統合してからベースマスクを生成する。",
            p_fuse, nparams(pr.feat_refine) + nparams(pr.feat_fuse),
        )
        proto_stages["proto_fuse"]["funcs"] = funcs_conv(pr.feat_fuse, feat_ms, f"model.{head_idx}.proto.feat_fuse", "feat_ms")

    p_cv1_in = p_fuse if is_proto26 else feats[0]
    p_cv1_var = "pf" if is_proto26 else f"x{det.f[0]}"
    proto_stages["proto_cv1"] = pack_stage(
        "proto_cv1", "proto", "proto.cv1 · Conv 3×3", f"Conv({c_proto_in}→{c_proto_mid}, k=3, s=1)",
        f"model.{head_idx}.proto.cv1",
        f"p0 = F.silu(F.batch_norm(F.conv2d({p_cv1_var}, proto.cv1.conv.weight, padding=1), proto.cv1.bn))",
        "ProtoNet の 1 段目（全スケール共有）。80×80 の空間特徴をマスク生成向けに整える。",
        p_cv1, nparams(pr.cv1),
    )
    proto_stages["proto_up"] = pack_stage(
        "proto_up", "proto", "proto.up · ConvT 2×2", f"ConvTranspose2d({c_proto_mid}→{c_proto_mid}, k=2, s=2)",
        f"model.{head_idx}.proto.upsample",
        "p1 = F.conv_transpose2d(p0, proto.upsample.weight, proto.upsample.bias, stride=2)",
        "学習可能な転置畳み込み（ConvTranspose2d）で解像度を 80×80 → 160×160（2 倍）へ引き上げ、細かい輪郭を表現できるようにする。",
        p_up, nparams(pr.upsample),
    )
    proto_stages["proto_cv2"] = pack_stage(
        "proto_cv2", "proto", "proto.cv2 · Conv 3×3", f"Conv({c_proto_mid}→{c_proto_mid}, k=3, s=1)",
        f"model.{head_idx}.proto.cv2",
        "p2 = F.silu(F.batch_norm(F.conv2d(p1, proto.cv2.conv.weight, padding=1), proto.cv2.bn))",
        "160×160 解像度での 3×3 畳み込み。転置畳み込みの格子アーティファクトを滑らかにし、物体境界に沿った空間特徴を作る。",
        p_cv2, nparams(pr.cv2),
    )
    proto_stages["proto_cv3"] = pack_stage(
        "proto_cv3", "proto", "proto.cv3 · 32 マスク", f"Conv({c_proto_mid}→{nm}, k=1, s=1)",
        f"model.{head_idx}.proto.cv3",
        "protos = F.silu(F.batch_norm(F.conv2d(p2, proto.cv3.conv.weight), proto.cv3.bn))  # (1,32,160,160)",
        f"ProtoNet の最終出力。画像全体に対して {nm} 枚のベースマスク（Prototype Masks, 160×160）を生成する。各検出物体の {nm}ch マスク係数と線形結合して個別マスクを作る。",
        p_cv3, nparams(pr.cv3),
    )
    proto_stages["proto_cv1"]["funcs"] = funcs_conv(pr.cv1, p_cv1_in, f"model.{head_idx}.proto.cv1", p_cv1_var)
    proto_stages["proto_up"]["funcs"] = funcs_convt(pr.upsample, p_cv1, f"model.{head_idx}.proto.upsample", "p0")
    proto_stages["proto_cv2"]["funcs"] = funcs_conv(pr.cv2, p_up, f"model.{head_idx}.proto.cv2", "p1")
    proto_stages["proto_cv3"]["funcs"] = funcs_conv(pr.cv3, p_cv2, f"model.{head_idx}.proto.cv3", "p2")

    seg_data = dict(
        nm=nm, H=PH, W=PW,
        protos=[dict(idx=k, img=png_gray(proto_np[k], 64)) for k in range(nm)],
    )

IN_NAMES = [f"x{j}" for j in det.f]
SCALE_ROLES = ["小さい物体用", "中くらいの物体用", "大きい物体用"]
BOX_IDS = ["cv2_0", "cv2_1", "cv2_2", "dfl"]
CLS_IDS = ["cv3_0_0", "cv3_0_1", "cv3_1_0", "cv3_1_1", "cv3_2", "sig"] if has_dw else ["cv3_0", "cv3_1", "cv3_2", "sig"]
EXTRA_IDS = ["cv4_0", "cv4_1", "cv4_2"]
PROTO_IDS = (["proto_fuse"] if is_proto26 else []) + ["proto_cv1", "proto_up", "proto_cv2", "proto_cv3"]
STAGE_ORDER = ["in", *BOX_IDS, *CLS_IDS, *EXTRA_IDS, *PROTO_IDS]

scales_data = []
box_raw_list, cls_raw_list, cls_sig_list, mc_raw_list = [], [], [], []
proto_params = int(sum(proto_stages[k]["params"] for k in PROTO_IDS))

with torch.no_grad():
    for s, f in enumerate(feats):
        stride = int(det.stride[s])
        C_in, H, W = f.shape[1], f.shape[2], f.shape[3]
        cv2_m, cv3_m, cv4_m = det.cv2[s], det.cv3[s], det.cv4[s]
        c2_hid = int(cv2_m[0].conv.out_channels)
        c2_out = int(cv2_m[2].out_channels)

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

        m0 = cv4_m[0](f)
        m1 = cv4_m[1](m0)
        m2 = cv4_m[2](m1)

        box_raw_list.append(b2[0])
        cls_raw_list.append(c2[0])
        cls_sig_list.append(csig[0])
        mc_raw_list.append(m2[0])

        stages = {
            "in": pack_stage(
                "in", "in", f"入力 {IN_NAMES[s]} (P{s+3}/{stride})", f"PAN 出力 · {C_in}ch",
                f"model.{det.f[s]}", f"{IN_NAMES[s]}  # {head_cls} への入力 (1,{C_in},{H},{W})",
                f"Neck (PAN) の L{det.f[s]} から受け取る {SCALE_ROLES[s]}の特徴マップ。Box 枝（cv2.{s}）・Class 枝（cv3.{s}）・Mask 係数枝（cv4.{s}）の 3 本に分岐する"
                + ("（さらに Proto26 は P3+P4+P5 を融合してベースマスクを生成）。" if is_proto26 else ("（さらに P3 は全スケール共有の ProtoNet にも入力）。" if s == 0 else f"（ProtoNet は {IN_NAMES[0]} から共有生成）。")),
                f, 0,
            ),
            "cv2_0": pack_stage(
                "cv2_0", "box", "cv2.0 · Conv 3×3", f"Conv({C_in}→{c2_hid}, k=3, s=1)",
                f"model.{head_idx}.cv2.{s}.0", f"b0 = F.silu(F.batch_norm(F.conv2d({IN_NAMES[s]}, cv2.{s}.0.conv.weight, padding=1), cv2.{s}.0.bn))",
                f"Box 回帰枝の 1 段目。3×3 畳み込みで {C_in}ch から {c2_hid}ch へ変換し、物体の輪郭・境界位置を捉える特徴を作る。",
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
                (f"YOLO26 は DFL を廃止し、4ch の直接予測値（×{stride} でピクセル）を箱とマスク切り抜き範囲に使う。"
                 if reg_max == 1 else
                 f"{c2_out}ch を 4×{reg_max} に並べて softmax を取り、期待値で 4 辺距離（×{stride} でピクセル）に変換する。マスクの切り抜き範囲にも使う。"),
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
                "Depthwise 分離畳み込みの 2 段目（Pointwise 1×1）。最終分類の直前特徴を作る。",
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
                f"Class 分類枝の 2 段目。標準 3×3 畳み込みで {c3_hid}ch のクラス識別特徴を洗練する。",
                c1, nparams(cv3_m[1]),
            )
            c_last_in, c_last_var = c1, "c1"

        stages["cv3_2"] = pack_stage(
            "cv3_2", "cls", "cv3.2 · Conv2d 1×1", f"Conv2d({c3_hid}→{nc}, k=1, bias=True)",
            f"model.{head_idx}.cv3.{s}.2", f"logits = F.conv2d({c_last_var}, cv3.{s}.2.weight, cv3.{s}.2.bias)",
            f"Class 枝の最終 1×1 畳み込み（BN・SiLU なし）。COCO {nc} クラスの生ロジットを出力する。",
            c2, nparams(cv3_m[2]), mean_mode="mean_raw",
        )
        stages["sig"] = pack_stage(
            "sig", "cls", f"Sigmoid · {nc}ch 確信度", f"torch.sigmoid(logits) → {nc}ch",
            f"model.{head_idx} (post)", "probs = logits.sigmoid()  # 各クラス 0〜1 の確信度",
            "生ロジットに Sigmoid を適用して 0〜1 のクラス確信度に変換する。",
            csig, 0, mean_mode="max_sqrt",
        )
        stages["cv4_0"] = pack_stage(
            "cv4_0", "mask", "cv4.0 · Conv 3×3", f"Conv({C_in}→{nm}, k=3, s=1)",
            f"model.{head_idx}.cv4.{s}.0", f"m0 = F.silu(F.batch_norm(F.conv2d({IN_NAMES[s]}, cv4.{s}.0.conv.weight, padding=1), cv4.{s}.0.bn))",
            f"Mask 係数枝の 1 段目。3×3 畳み込みで {C_in}ch から {nm}ch へ変換し、各物体が {nm} 枚のベースマスクをどう組み合わせるかの手がかりを作る。",
            m0, nparams(cv4_m[0]),
        )
        stages["cv4_1"] = pack_stage(
            "cv4_1", "mask", "cv4.1 · Conv 3×3", f"Conv({nm}→{nm}, k=3, s=1)",
            f"model.{head_idx}.cv4.{s}.1", f"m1 = F.silu(F.batch_norm(F.conv2d(m0, cv4.{s}.1.conv.weight, padding=1), cv4.{s}.1.bn))",
            f"Mask 係数枝の 2 段目。{nm}ch の空間特徴を洗練し、重なり合う物体同士を区別する係数表現を作る。",
            m1, nparams(cv4_m[1]),
        )
        stages["cv4_2"] = pack_stage(
            "cv4_2", "mask", f"cv4.2 · {nm}ch 係数", f"Conv2d({nm}→{nm}, k=1, bias=True)",
            f"model.{head_idx}.cv4.{s}.2", f"mc = F.conv2d(m1, cv4.{s}.2.weight, cv4.{s}.2.bias)  # {nm}ch 係数 (正/負)",
            f"Mask 係数枝の最終 1×1 畳み込み（BN・SiLU なし）。各マスで ProtoNet の {nm} 枚ベースマスクに対する重み係数（正＝強調、負＝打ち消し）を出力する。",
            m2, nparams(cv4_m[2]),
        )
        stages.update(proto_stages)

        side_names = ["左 (l)", "上 (t)", "右 (r)", "下 (b)"]
        stages["dfl"]["sides"] = [
            dict(name=side_names[k], img=png_gray(dfl_exp[k].numpy(), H),
                 mean=r4(dfl_exp[k].mean()), max=r4(dfl_exp[k].max()))
            for k in range(4)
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
        stages["cv3_2"]["funcs"] = funcs_conv2d(cv3_m[2], c_last_in, f"model.{head_idx}.cv3.{s}.2", c_last_var, f"COCO {nc} クラスの生ロジットを出力する。")
        stages["sig"]["funcs"] = funcs_sigmoid(c2, nc, head_idx)
        stages["cv4_0"]["funcs"] = funcs_conv(cv4_m[0], f, f"model.{head_idx}.cv4.{s}.0", IN_NAMES[s])
        stages["cv4_1"]["funcs"] = funcs_conv(cv4_m[1], m0, f"model.{head_idx}.cv4.{s}.1", "m0")
        stages["cv4_2"]["funcs"] = funcs_conv2d(cv4_m[2], m1, f"model.{head_idx}.cv4.{s}.2", "m1", f"{nm}ch マスク係数（正＝強調、負＝打ち消し）を出力する。")

        scales_data.append(dict(
            s=s, name=f"P{s+3}/{stride}", role=SCALE_ROLES[s], inName=IN_NAMES[s],
            stride=stride, C_in=int(C_in), H=int(H), W=int(W),
            maxscore=round(float(csig[0].max()), 5),
            boxParams=int(nparams(cv2_m)), clsParams=int(nparams(cv3_m)),
            maskParams=int(nparams(cv4_m)), protoParams=proto_params,
            stages=stages,
        ))

offs = [0]
for sc in scales_data:
    offs.append(offs[-1] + sc["H"] * sc["W"])


def make_dfl_for_scale(cid, s):
    sc_map = cls_sig_list[s][cid]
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
        cls=names[cid], score=round(float(sc_map[gy, gx]), 5),
        probs=probs, expect=expect,
    )


def make_dfl_global(cid):
    anchor = int(torch.argmax(scores[cid]))
    lv = max(i for i in range(3) if anchor >= offs[i])
    return make_dfl_for_scale(cid, lv)


classes = {}
bins_dfl = torch.arange(reg_max, dtype=torch.float32).view(1, reg_max, 1, 1) if reg_max > 1 else None

for rank, cid in enumerate(class_order):
    cls_max_v = float(cls_max[cid])
    scale_hi = max(cls_max_v, 1e-5)

    # ProtoNet 逆伝播
    cls_boxes = [b for b in boxes if b["cls"] == cid]
    pr = det.proto
    fg_ps = [t.clone().requires_grad_(True) for t in feats]
    _, pf_g, p0, p1, p2, p3 = run_proto_steps(pr, fg_ps)
    if pf_g is not None:
        pf_g.retain_grad()
    for pt in (p0, p1, p2, p3):
        pt.retain_grad()

    if cls_boxes:
        p_target = torch.tensor(0.0)
        for cb in cls_boxes:
            mc_t = torch.tensor(cb["mc"], dtype=torch.float32).view(nm, 1, 1)
            ml = (p3[0] * mc_t).sum(0)
            x1, y1, x2, y2 = [max(0, min(PW, int(round(v * PW / 640.0)))) for v in cb["xyxy"]]
            x2, y2 = max(x1 + 1, x2), max(y1 + 1, y2)
            p_target = p_target + torch.relu(ml[y1:y2, x1:x2]).sum()
        pinfo = f"「{names[cid]}」検出 {len(cls_boxes)} 個の箱領域における合成マスク（Σ c_k·P_k）から ProtoNet 内を逆伝播"
    else:
        anchor = int(torch.argmax(scores[cid]))
        lv = max(i for i in range(3) if anchor >= offs[i]); local = anchor - offs[lv]
        gy, gx = divmod(local, scales_data[lv]["W"])
        mc_t = mc_raw_list[lv][:, gy, gx].detach().view(nm, 1, 1)
        p_target = torch.relu((p3[0] * mc_t).sum(0)).sum()
        pinfo = f"「{names[cid]}」最大反応アンカー（P{lv+3}）の {nm}ch マスク係数 × ベースマスクから ProtoNet 内を逆伝播"
    if float(p_target.detach()) <= 1e-8:
        p_target = (p3[0] * mc_t).sum()
    p_target.backward()

    proto_cams = {}
    p_cam_side = 80 if rank < 10 else 48
    p_pairs = ([("proto_fuse", pf_g)] if is_proto26 else []) + [("proto_cv1", p0), ("proto_up", p1), ("proto_cv2", p2), ("proto_cv3", p3)]
    for sid, tens in p_pairs:
        A_t, G_t = tens[0].detach(), tens.grad[0].detach()
        prod = G_t * A_t
        hr = torch.relu(prod.sum(0)).numpy()
        pos_prod = torch.relu(prod)
        imp = pos_prod.sum(dim=(1, 2)).numpy()
        if float(imp.max()) > 1e-12:
            tot = float(imp.sum()) + 1e-12
            ch_list = []
            for c in np.argsort(-imp)[:6]:
                c = int(c)
                if float(imp[c]) <= 1e-12:
                    continue
                item = dict(idx=c, share=round(float(imp[c] / tot), 3))
                if rank < 10:
                    item["img"] = png_cam(pos_prod[c].numpy(), 64)
                ch_list.append(item)
            proto_cams[sid] = dict(cam=png_cam(hr, p_cam_side), ch=ch_list)
        else:
            proto_cams[sid] = dict(cam=None, ch=[])

    per_scale = []
    for s in range(3):
        H = scales_data[s]["H"]
        stride = scales_data[s]["stride"]
        cam_side = min(H, 64 if rank < 10 else 40)
        ch_side = min(H, 64)
        cams = dict(proto_cams)

        # Class 枝 (cv3)
        fg = feats[s].clone().requires_grad_(True)
        cv3_m = det.cv3[s]
        if has_dw:
            c00 = cv3_m[0][0](fg); c00.retain_grad()
            c01 = cv3_m[0][1](c00); c01.retain_grad()
            c10 = cv3_m[1][0](c01); c10.retain_grad()
            c11 = cv3_m[1][1](c10); c11.retain_grad()
            c2 = cv3_m[2](c11)
            cv3_pairs = [("in", fg), ("cv3_0_0", c00), ("cv3_0_1", c01), ("cv3_1_0", c10), ("cv3_1_1", c11)]
        else:
            c0 = cv3_m[0](fg); c0.retain_grad()
            c1 = cv3_m[1](c0); c1.retain_grad()
            c2 = cv3_m[2](c1)
            cv3_pairs = [("in", fg), ("cv3_0", c0), ("cv3_1", c1)]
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

        for sid, tens in cv3_pairs:
            A_t, G_t = tens[0].detach(), tens.grad[0].detach()
            prod = G_t * A_t
            hr = torch.relu(prod.sum(0)).numpy()
            pos_prod = torch.relu(prod)
            imp = pos_prod.sum(dim=(1, 2)).numpy()
            if float(imp.max()) > 1e-12:
                tot = float(imp.sum()) + 1e-12
                ch_list = []
                for c in np.argsort(-imp)[:6]:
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

        # Box 枝 (cv2)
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
            binfo = f"P{s+3}/{stride} の「{names[cid]}」検出 {int(mask_b.sum())} マスの {dist_lbl}から cv2 内を逆伝播"
        else:
            flat_idx = int(torch.argmax(probs_det))
            gy, gx = divmod(flat_idx, H)
            b_target = dfl_exp_g[:, gy, gx].sum()
            binfo = f"P{s+3}/{stride} の「{names[cid]}」最大反応マス ({gx},{gy}) の {dist_lbl}から cv2 内を逆伝播"
        b_target.backward()

        for sid, tens in [("cv2_0", b0), ("cv2_1", b1), ("cv2_2", b2)]:
            A_t, G_t = tens[0].detach(), tens.grad[0].detach()
            abs_prod = (G_t * A_t).abs()
            hr = abs_prod.sum(0).numpy()
            imp = abs_prod.sum(dim=(1, 2)).numpy()
            if float(imp.max()) > 1e-12:
                tot = float(imp.sum()) + 1e-12
                ch_list = []
                for c in np.argsort(-imp)[:6]:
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

        # Mask 係数枝 (cv4)
        fg_m = feats[s].clone().requires_grad_(True)
        cv4_m = det.cv4[s]
        m0 = cv4_m[0](fg_m); m0.retain_grad()
        m1 = cv4_m[1](m0); m1.retain_grad()
        m2 = cv4_m[2](m1); m2.retain_grad()
        if mask_b.any():
            m_target = (m2[0, :, mask_b].abs() * probs_det[mask_b]).sum()
            minfo = f"P{s+3}/{stride} の「{names[cid]}」検出 {int(mask_b.sum())} マスの {nm}ch マスク係数から cv4 内を逆伝播"
        else:
            flat_idx = int(torch.argmax(probs_det))
            gy, gx = divmod(flat_idx, H)
            m_target = m2[0, :, gy, gx].abs().sum()
            minfo = f"P{s+3}/{stride} の「{names[cid]}」最大反応マス ({gx},{gy}) の {nm}ch マスク係数から cv4 内を逆伝播"
        m_target.backward()

        for sid, tens in [("cv4_0", m0), ("cv4_1", m1), ("cv4_2", m2)]:
            A_t, G_t = tens[0].detach(), tens.grad[0].detach()
            abs_prod = (G_t * A_t).abs()
            hr = abs_prod.sum(0).numpy()
            imp = abs_prod.sum(dim=(1, 2)).numpy()
            if float(imp.max()) > 1e-12:
                tot = float(imp.sum()) + 1e-12
                ch_list = []
                for c in np.argsort(-imp)[:6]:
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

        dfl_np = dfl_exp_g.detach().numpy()
        pr_np = probs_det.numpy()
        pmax = float(pr_np.max())
        w_cls = np.where(pr_np > 0.25, pr_np / (pmax + 1e-8), 0.0) if mask_b.any() else (pr_np / (pmax + 1e-8)) ** 4
        dfl_cam = png_cam((np.abs(dfl_np).mean(0) * w_cls), cam_side)
        dfl_sides = [
            dict(name=scales_data[s]["stages"]["dfl"]["sides"][k]["name"],
                 img=png_cam(np.maximum(dfl_np[k], 0.0) * w_cls, min(H, 48)))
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
            maskInfo=minfo,
            protoInfo=pinfo,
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
    modelId=cfg["id"],
    headType="seg",
    headCls=head_cls,
    title=f"{cfg['title']} {head_cls} Head",
    parentPage=cfg["out_html"],
    parentLabel=f"← {cfg['title']} 全体",
    headIdx=head_idx,
    regMax=reg_max,
    isProto26=is_proto26,
    inNames=IN_NAMES,
    boxIds=BOX_IDS,
    clsIds=CLS_IDS,
    protoIds=PROTO_IDS,
    outShape=list(pred.shape),
    source=src_name, orig=[img0.shape[1], img0.shape[0]], version=ultralytics.__version__,
    detectParams=int(nparams(det)), image=jpg(img),
    names={int(k): v for k, v in names.items()},
    seg=seg_data,
    stageOrder=STAGE_ORDER, scales=scales_data,
    candidates=len(cands), cands=cands, boxes=boxes,
    dfl=make_dfl_global(best_cls),
    classOrder=class_order, classes=classes,
)
json.dump(data, open(OUT, "w"), separators=(",", ":"))
print(cfg["title"], head_cls, "->", OUT, OUT.stat().st_size // 1024, "KB", "stages", len(STAGE_ORDER), "classes", len(classes), "boxes", len(boxes))
