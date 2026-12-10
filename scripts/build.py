"""src/ と data/ を結合し、各 YOLO モデルの *_viz.html と Head 可視化ページを docs/ へ出力する。"""
import json, pathlib, re, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import DOCS_DIR, MODEL_NAV_ORDER, MODELS

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
SHARED = SRC / "shared"
DATA = ROOT / "data"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def read(path):
    return path.read_text(encoding="utf-8")


def _match_pt_fn(u, sid, funcs):
    """Head ステージ内の ONNX 演算に対応する PyTorch 関数ステップ番号 (ptFn) を返す。"""
    if not funcs:
        return None
    op = u["onnxOp"]
    name = u["onnxName"]
    fops = [f["op"] for f in funcs]
    if fops == ["F.conv2d", "F.silu"]:
        if sid == "proto_fuse" and "/feat_fuse/" not in name:
            return None
        if op == "Conv":
            return 0  # ONNX Conv は BN 融合済みで PyTorch F.conv2d と 1:1 一致
        if op == "Mul" and "/act/" in name:
            return 1  # Conv * Sigmoid = F.silu 出力と一致
        return None
    if fops == ["F.conv2d", "F.silu", "F.conv2d", "F.silu"]:
        idx = 2 if (".0.1/" in name or ".1.1/" in name) else 0
        if op == "Conv":
            return idx
        if op == "Mul" and "/act/" in name:
            return idx + 1
        return None
    if fops == ["F.conv2d", "F.batch_norm", "F.silu"]:
        if sid == "proto_fuse" and "/feat_fuse/" not in name:
            return None
        if op == "Conv":
            return 1  # ONNX Conv は BN 融合済みのため F.batch_norm 出力と一致
        if op == "Mul" and "/act/" in name:
            return 2  # Conv * Sigmoid = F.silu 出力と一致
        return None
    if len(funcs) == 1:
        if (
            (op == "Conv" and fops[0] == "F.conv2d")
            or (op == "ConvTranspose" and fops[0] == "F.conv_transpose2d")
            or (op == "Sigmoid" and fops[0] == "torch.sigmoid")
            or (op in ("Gemm", "MatMul") and fops[0] == "F.linear")
            or (op in ("Softmax", "ArgMax") and fops[0] == "Tensor.softmax")
        ):
            return 0
        return None
    if sid == "dfl":
        if "/dfl/Reshape" in name and not name.endswith("_1"):
            return 0
        if op == "Softmax":
            return 1 if len(funcs) > 1 else None
        if "/dfl/conv/Conv" in name or "/dfl/Reshape_1" in name:
            return 2 if len(funcs) > 2 else None
        if fops[0] == "nn.Identity" and op in ("Slice", "Sub", "Add", "Div", "Mul"):
            return 1 if len(funcs) > 1 else None
        return None
    if sid == "kpt":
        if op == "Reshape" and isinstance(u.get("out"), list) and len(u["out"]) == 4:
            return 0
        if op == "Add":
            return 1 if len(funcs) > 1 else None
        if op == "Mul":
            return 2 if len(funcs) > 2 else None
        if op == "Sigmoid":
            return 3 if len(funcs) > 3 else None
    if sid == "ang":
        if op == "Sigmoid":
            return 0
        if op in ("Sub", "Mul"):
            return 1 if len(funcs) > 1 else None
    if sid == "pool":
        if op == "GlobalAveragePool":
            return 0
        if op == "Flatten":
            return 1 if len(funcs) > 1 else None
    if sid == "head_out":
        if op == "Conv":
            return 0
        if op == "Clip":
            return 1 if len(funcs) > 1 else None
        if op == "Exp":
            return 2 if len(funcs) > 2 else None
    if sid == "enc_sel":
        if "enc_output" in name and op in ("Gemm", "MatMul", "LayerNormalization"):
            return 0
        if op == "TopK":
            return 1 if len(funcs) > 1 else None
    if sid.startswith("dec_"):
        if "self_attn" in name and op in ("Gemm", "MatMul", "Softmax"):
            return 0
        if "cross_attn" in name and op == "GridSample":
            return 1 if len(funcs) > 1 else None
        if ("linear2" in name or "norm3" in name) and op in ("Gemm", "LayerNormalization"):
            return 2 if len(funcs) > 2 else None
    return None


def _assign_special_head_ops(head_type, ox_units):
    """単一スケール特殊 Head (classify / depth / sem / rtdetr) の ONNX 演算をステージへ割り当てる。"""
    assigned = {}
    for u in ox_units:
        rel = re.sub(r"^/model\.\d+/", "", u["onnxName"])
        uid = u["u"]
        if head_type == "classify":
            if rel.startswith("conv/"):
                assigned[uid] = ([0], "conv")
            elif u["onnxOp"] in ("GlobalAveragePool", "Flatten") or rel.startswith("pool/"):
                assigned[uid] = ([0], "pool")
            elif rel.startswith("linear/") or u["onnxOp"] in ("Gemm", "MatMul"):
                assigned[uid] = ([0], "linear")
            elif u["onnxOp"] == "Softmax":
                assigned[uid] = ([0], "softmax")
            else:
                assigned[uid] = ([0], "out")
        elif head_type == "depth":
            if rel.startswith("proj.0/"):
                assigned[uid] = ([0], "proj_0")
            elif rel.startswith("proj.1/"):
                assigned[uid] = ([0], "proj_1")
            elif rel.startswith("proj.2/"):
                assigned[uid] = ([0], "proj_2")
            elif rel.startswith("refine.1/"):
                assigned[uid] = ([0], "refine_1")
            elif rel.startswith("refine.0/"):
                assigned[uid] = ([0], "refine_0")
            elif rel.startswith("head/head.0/"):
                assigned[uid] = ([0], "head_0")
            elif rel.startswith("head/head.1/"):
                assigned[uid] = ([0], "head_up")
            elif rel.startswith("head/head.2/"):
                assigned[uid] = ([0], "head_2")
            elif rel.startswith("head/head.3/"):
                assigned[uid] = ([0], "head_out")
            else:
                src_sids = {assigned[s][1] for s in u["srcs"] if s in assigned}
                if src_sids & {"proj_2", "proj_1"} and not (src_sids & {"refine_1", "proj_0"}):
                    assigned[uid] = ([0], "refine_1")
                elif src_sids & {"refine_1", "proj_0"}:
                    assigned[uid] = ([0], "refine_0")
                elif src_sids & {"head_out"}:
                    assigned[uid] = ([0], "head_out")
                else:
                    assigned[uid] = ([0], "out")
        elif head_type == "sem":
            if rel.startswith("classifier/classifier.0/"):
                assigned[uid] = ([0], "cls_0")
            elif rel.startswith("classifier/classifier.1/"):
                assigned[uid] = ([0], "cls_1")
            else:
                assigned[uid] = ([0], "softmax")
        elif head_type == "rtdetr":
            m_dec = re.search(r"decoder/(?:layers|dec_bbox_head|dec_score_head)\.(\d+)/", rel)
            if rel.startswith("input_proj.0/"):
                assigned[uid] = ([0], "proj_0")
            elif rel.startswith("input_proj.1/"):
                assigned[uid] = ([0], "proj_1")
            elif rel.startswith("input_proj.2/"):
                assigned[uid] = ([0], "proj_2")
            elif m_dec:
                assigned[uid] = ([0], f"dec_{m_dec.group(1)}")
            elif rel.startswith(("enc_output/", "enc_score_head/", "enc_bbox_head/")) or u["onnxOp"] == "TopK":
                assigned[uid] = ([0], "enc_sel")
            else:
                src_sids = {assigned[s][1] for s in u["srcs"] if s in assigned}
                if len(src_sids) == 1 and next(iter(src_sids)).startswith("proj_") and u["onnxOp"] in ("Reshape", "Transpose"):
                    assigned[uid] = ([0], next(iter(src_sids)))
                else:
                    assigned[uid] = ([0], "out")
    return assigned


def build_head_onnx_json(model_id, head_data_path):
    """data/<model>/onnx_ops.json の Head 層全 ONNX 演算を各スケール・ステージへ割り当てた JSON 文字列を返す。"""
    cfg = MODELS[model_id]
    ddir = ROOT / cfg["data_dir"]
    ox = json.loads(read(ddir / "onnx_ops.json"))
    hd = json.loads(read(head_data_path))
    head_l = max(int(k) for k in ox)
    ox_units = ox[str(head_l)]["units"]
    n_scales = len(hd["scales"])
    all_scales = list(range(n_scales))

    if n_scales == 1:
        assigned = _assign_special_head_ops(hd["headType"], ox_units)
    else:
        path_map = {}
        for s, sc in enumerate(hd["scales"]):
            for sid, st in sc["stages"].items():
                if sid in ("in", "dfl", "sig", "kpt", "ang"):
                    continue
                path_map.setdefault(st["path"], []).append((s, sid))

        assigned = {}
        for u in ox_units:
            rel = re.sub(r"^/model\.\d+/", "", u["onnxName"])
            if rel.startswith("proto/"):
                if rel.startswith(("proto/feat_refine", "proto/Resize", "proto/Add", "proto/feat_fuse")):
                    assigned[u["u"]] = (all_scales, "proto_fuse")
                elif rel.startswith("proto/cv1/"):
                    assigned[u["u"]] = (all_scales, "proto_cv1")
                elif rel.startswith("proto/upsample/"):
                    assigned[u["u"]] = (all_scales, "proto_up")
                elif rel.startswith("proto/cv2/"):
                    assigned[u["u"]] = (all_scales, "proto_cv2")
                elif rel.startswith("proto/cv3/"):
                    assigned[u["u"]] = (all_scales, "proto_cv3")
                continue
            if rel.startswith("dfl/"):
                assigned[u["u"]] = (all_scales, "dfl")
                continue
            parts = rel.split("/")[:-1]
            clean = []
            for seg in parts:
                if seg in ("conv", "act"):
                    continue
                if clean and seg.startswith(clean[-1] + "."):
                    clean[-1] = seg
                else:
                    clean.append(seg)
            if clean:
                suffix = ".".join(clean)
                matched = []
                for p, targets in path_map.items():
                    if p.endswith("." + suffix):
                        matched.extend(targets)
                if matched:
                    assigned[u["u"]] = (sorted(set(s for s, _ in matched)), matched[0][1])
                    continue

        branch, scale_of = {}, {}
        for u in ox_units:
            uid = u["u"]
            if uid in assigned:
                sc_list, sid = assigned[uid]
                if sid.startswith("cv2") or sid == "dfl":
                    branch[uid] = "box"
                elif sid.startswith("cv3"):
                    branch[uid] = "cls"
                elif sid.startswith("cv4"):
                    branch[uid] = "kpt" if hd["headType"] == "pose" else "ang" if hd["headType"] == "obb" else "mask"
                elif sid.startswith("proto"):
                    branch[uid] = "proto"
                if len(sc_list) == 1:
                    scale_of[uid] = sc_list[0]
            else:
                src_branches = set(branch[s] for s in u["srcs"] if s in branch)
                src_scales = set(scale_of[s] for s in u["srcs"] if s in scale_of)
                if len(src_branches) == 1:
                    b = next(iter(src_branches))
                    branch[uid] = b
                    if len(src_scales) == 1 and u["onnxOp"] == "Reshape":
                        scale_of[uid] = next(iter(src_scales))
                else:
                    branch[uid] = "mix"
                b = branch[uid]
                if b == "box":
                    assigned[uid] = ([scale_of[uid]] if uid in scale_of else all_scales, "dfl")
                elif b == "cls":
                    assigned[uid] = ([scale_of[uid]] if uid in scale_of else all_scales, "sig")
                elif b == "kpt":
                    assigned[uid] = ([scale_of[uid]] if uid in scale_of else all_scales, "kpt")
                elif b == "ang":
                    assigned[uid] = ([scale_of[uid]] if uid in scale_of else all_scales, "ang")
                elif b == "mask":
                    assigned[uid] = ([scale_of[uid]] if uid in scale_of else all_scales, "cv4_2" if uid in scale_of else "out")
                else:
                    assigned[uid] = (all_scales, "out")

    assert len(assigned) == len(ox_units), f"{model_id}: unmapped ONNX head ops ({len(assigned)}/{len(ox_units)})"

    scales = [{} for _ in range(n_scales)]
    for u in ox_units:
        sc_list, sid = assigned[u["u"]]
        shared = len(sc_list) > 1
        for s in sc_list:
            funcs = hd["scales"][s]["stages"].get(sid, {}).get("funcs", [])
            entry = {
                "u": u["u"],
                "kind": u["kind"],
                "onnxOp": u["onnxOp"],
                "onnxName": u["onnxName"],
                "out": u["out"],
                "params": u["params"],
                "lhs": u["lhs"],
                "rhs": u["rhs"],
                "cmt": u["cmt"],
                "attrs": u["attrs"],
                "inputs": u["inputs"],
                "outputs": u["outputs"],
                "shared": shared,
                "ptFn": _match_pt_fn(u, sid, funcs),
            }
            scales[s].setdefault(sid, []).append(entry)

    payload = {
        "file": cfg["weights"].replace(".pt", ".onnx"),
        "layer": head_l,
        "total": len(ox_units),
        "scales": scales,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def wrap_html(title, css, html, js):
    return (
        "<!doctype html>\n"
        '<html lang="ja"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        f"<title>{title}</title>\n"
        f"<style>\n{css}</style>\n"
        "</head><body>\n"
        f"{html}\n"
        f"<script>\n{js}</script>\n"
        "</body></html>\n"
    )


def build_page(out_name, title, page_dir, js_files, replacements):
    pdir = SRC / page_dir
    css = read(SHARED / "base.css") + "\n" + read(pdir / "style.css")
    html = read(pdir / "index.html")
    js = read(SHARED / "common.js") + "\n" + "\n".join(read(pdir / f) for f in js_files)
    for token, data_src in replacements.items():
        js = js.replace(token, read(data_src) if isinstance(data_src, pathlib.Path) else data_src)
    full = wrap_html(title, css, html, js)
    out = DOCS_DIR / out_name
    out.write_text(full, encoding="utf-8")
    print("ok", out.relative_to(ROOT), len(full) // 1024, "KB")


if __name__ == "__main__":
    HEAD_PAGES = [
        ("yolov8", "v8", "yolov8n_detect_head_viz.html", "YOLOv8n Detect Head — 各中間層の可視化", "Detect Head 詳細 →", DATA / "yolov8" / "detect_data.json"),
        ("yolov8_seg", "v8-seg", "yolov8n_segment_head_viz.html", "YOLOv8n-seg Segment Head — 各中間層の可視化", "Segment Head 詳細 →", DATA / "yolov8_seg" / "segment_head_data.json"),
        ("yolov8_pose", "v8-pose", "yolov8n_pose_head_viz.html", "YOLOv8n-pose Pose Head — 各中間層の可視化", "Pose Head 詳細 →", DATA / "yolov8_pose" / "pose_head_data.json"),
        ("yolov8_obb", "v8-obb", "yolov8n_obb_head_viz.html", "YOLOv8n-obb OBB Head — 各中間層の可視化", "OBB Head 詳細 →", DATA / "yolov8_obb" / "obb_head_data.json"),
        ("yolov8_cls", "v8-cls", "yolov8n_cls_head_viz.html", "YOLOv8n-cls Classify Head — 各中間層の可視化", "Classify Head 詳細 →", DATA / "yolov8_cls" / "special_head_data.json"),
        ("yolov9", "v9", "yolov9t_detect_head_viz.html", "YOLOv9t Detect Head — 各中間層の可視化", "Detect Head 詳細 →", DATA / "yolov9" / "detect_data.json"),
        ("yolov10", "v10", "yolov10n_detect_head_viz.html", "YOLOv10n v10Detect Head — 各中間層の可視化", "v10Detect Head 詳細 →", DATA / "yolov10" / "detect_data.json"),
        ("yolo11", "11", "yolo11n_detect_head_viz.html", "YOLO11n Detect Head — 各中間層の可視化", "Detect Head 詳細 →", DATA / "yolo11" / "detect_data.json"),
        ("yolo11_seg", "11-seg", "yolo11n_segment_head_viz.html", "YOLO11n-seg Segment Head — 各中間層の可視化", "Segment Head 詳細 →", DATA / "yolo11_seg" / "segment_head_data.json"),
        ("yolo11_pose", "11-pose", "yolo11n_pose_head_viz.html", "YOLO11n-pose Pose Head — 各中間層の可視化", "Pose Head 詳細 →", DATA / "yolo11_pose" / "pose_head_data.json"),
        ("yolo11_obb", "11-obb", "yolo11n_obb_head_viz.html", "YOLO11n-obb OBB Head — 各中間層の可視化", "OBB Head 詳細 →", DATA / "yolo11_obb" / "obb_head_data.json"),
        ("yolo12", "12", "yolo12n_detect_head_viz.html", "YOLO12n Detect Head — 各中間層の可視化", "Detect Head 詳細 →", DATA / "yolo12" / "detect_data.json"),
        ("yolo26", "26", "yolo26n_detect_head_viz.html", "YOLO26n Detect Head — 各中間層の可視化", "Detect Head 詳細 →", DATA / "yolo26" / "detect_data.json"),
        ("yolo26_seg", "26-seg", "yolo26n_segment_head_viz.html", "YOLO26n-seg Segment26 Head — 各中間層の可視化", "Segment26 Head 詳細 →", DATA / "yolo26_seg" / "segment_head_data.json"),
        ("yolo26_pose", "26-pose", "yolo26n_pose_head_viz.html", "YOLO26n-pose Pose26 Head — 各中間層の可視化", "Pose26 Head 詳細 →", DATA / "yolo26_pose" / "pose_head_data.json"),
        ("yolo26_obb", "26-obb", "yolo26n_obb_head_viz.html", "YOLO26n-obb OBB26 Head — 各中間層の可視化", "OBB26 Head 詳細 →", DATA / "yolo26_obb" / "obb_head_data.json"),
        ("yolo26_depth", "26-depth", "yolo26n_depth_head_viz.html", "YOLO26n-depth Depth Head — 各中間層の可視化", "Depth Head 詳細 →", DATA / "yolo26_depth" / "special_head_data.json"),
        ("yolo26_sem", "26-sem", "yolo26n_sem_head_viz.html", "YOLO26n-sem SemanticSegment Head — 各中間層の可視化", "SemanticSegment Head 詳細 →", DATA / "yolo26_sem" / "special_head_data.json"),
        ("rtdetr_l", "RT-DETR", "rtdetr_l_head_viz.html", "RT-DETR-L RTDETRDecoder — 各中間層の可視化", "RTDETRDecoder 詳細 →", DATA / "rtdetr_l" / "special_head_data.json"),
    ]
    model_links_json = json.dumps(
        [
            {"id": mid, "label": MODELS[mid]["nav_label"], "file": MODELS[mid]["out_html"], "title": MODELS[mid].get("nav_title", MODELS[mid]["title"])}
            for mid in MODEL_NAV_ORDER if (ROOT / MODELS[mid]["data_dir"] / "data.json").exists()
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    head_pages_json = json.dumps(
        {mid: [fname, link_lbl] for mid, _lbl, fname, _ttl, link_lbl, dpath in HEAD_PAGES if dpath.exists()},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    head_nav_json = json.dumps(
        [{"key": mid, "label": lbl, "file": fname, "title": ttl.split(" — ")[0]} for mid, lbl, fname, ttl, _ll, dpath in HEAD_PAGES if dpath.exists()],
        ensure_ascii=False,
        separators=(",", ":"),
    )

    MAIN_JS = ["state.js", "diagram.js", "code.js", "views.js", "paint.js", "app.js", "infer.js"]
    for cfg in MODELS.values():
        ddir = ROOT / cfg["data_dir"]
        if not (ddir / "data.json").exists():
            continue
        build_page(
            cfg["out_html"],
            f"{cfg['title']} 計算モデル — 層の図・PyTorch コード・実際の値",
            "main",
            MAIN_JS,
            {
                "/*__DATA__*/": ddir / "data.json",
                "/*__OPS__*/": ddir / "ops.json",
                "/*__UNITVALS__*/": ddir / "units.json",
                "/*__ONNX_OPS__*/": ddir / "onnx_ops.json",
                "/*__MODEL_LINKS__*/": model_links_json,
                "/*__HEAD_PAGES__*/": head_pages_json,
            },
        )

    HEAD_JS = ["state.js", "diagram.js", "code.js", "views.js", "paint.js", "app.js"]
    for model_id, _lbl, out_name, title, _ll, dpath in HEAD_PAGES:
        if dpath.exists():
            build_page(
                out_name,
                title,
                "head",
                HEAD_JS,
                {"/*__HEAD_DATA__*/": dpath, "/*__HEAD_ONNX__*/": build_head_onnx_json(model_id, dpath), "/*__HEAD_NAV__*/": head_nav_json},
            )
