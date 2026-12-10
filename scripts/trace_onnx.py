"""各 YOLO モデルの *.pt を Ultralytics 標準の ONNX (*.onnx) へエクスポートし、
各層 (L0..LN-1) 内の全 ONNX 原始演算を onnx_ops.json に書き出す。

- 層の展開時に *.onnx と 1 対 1 で完全一致する演算ノード・属性・入出力シェイプ・重み統計を提供する
- 既存の data/<model>/ops.json (PyTorch ユニット) とも対応付け (ptUnit) を行う
"""
import argparse
import json
import math
import pathlib
import re
import shutil
import sys
import tempfile

import numpy as np
import onnx
from onnx import AttributeProto, TensorProto, numpy_helper, shape_inference
from ultralytics import RTDETR, YOLO

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import MODELS, REPO_ROOT, resolve_weights

DTYPE_NAMES = {
    TensorProto.UNDEFINED: "undefined",
    TensorProto.FLOAT: "float32",
    TensorProto.UINT8: "uint8",
    TensorProto.INT8: "int8",
    TensorProto.UINT16: "uint16",
    TensorProto.INT16: "int16",
    TensorProto.INT32: "int32",
    TensorProto.INT64: "int64",
    TensorProto.STRING: "string",
    TensorProto.BOOL: "bool",
    TensorProto.FLOAT16: "float16",
    TensorProto.DOUBLE: "float64",
    TensorProto.UINT32: "uint32",
    TensorProto.UINT64: "uint64",
    TensorProto.BFLOAT16: "bfloat16",
}


def _safe_float(val):
    if math.isnan(val):
        return "NaN"
    if math.isinf(val):
        return "Inf" if val > 0 else "-Inf"
    return round(float(val), 6)


def _dtype_name(elem_type):
    if elem_type in DTYPE_NAMES:
        return DTYPE_NAMES[elem_type]
    try:
        return TensorProto.DataType.Name(elem_type).lower()
    except Exception:
        return f"type_{elem_type}"


def _vi_info(vi):
    dtype = "unknown"
    shape = None
    if vi.type.HasField("tensor_type"):
        tt = vi.type.tensor_type
        dtype = _dtype_name(tt.elem_type)
        if tt.HasField("shape"):
            shape = []
            for d in tt.shape.dim:
                if d.HasField("dim_value"):
                    shape.append(int(d.dim_value))
                elif d.HasField("dim_param") and d.dim_param:
                    shape.append(d.dim_param)
                else:
                    shape.append("?")
    return dtype, shape


def _extract_attr(attr):
    t = attr.type
    if t == AttributeProto.FLOAT:
        return _safe_float(attr.f)
    if t == AttributeProto.INT:
        return int(attr.i)
    if t == AttributeProto.STRING:
        return attr.s.decode("utf-8", errors="replace")
    if t == AttributeProto.FLOATS:
        return [_safe_float(v) for v in attr.floats[:64]]
    if t == AttributeProto.INTS:
        return [int(v) for v in attr.ints[:64]]
    if t == AttributeProto.STRINGS:
        return [s.decode("utf-8", errors="replace") for s in attr.strings[:32]]
    if t == AttributeProto.TENSOR:
        arr = numpy_helper.to_array(attr.t)
        return dict(dtype=_dtype_name(attr.t.data_type), shape=list(arr.shape))
    return str(attr)


def _init_summary(tensor):
    dtype = _dtype_name(tensor.data_type)
    shape = [int(d) for d in tensor.dims]
    params = 1
    for d in shape:
        params *= d
    info = dict(dtype=dtype, shape=shape, params=int(params))
    try:
        arr = numpy_helper.to_array(tensor)
        info["bytes"] = int(arr.nbytes)
        flat = arr.reshape(-1)
        if len(flat) > 0:
            if np.issubdtype(arr.dtype, np.floating):
                sample = flat if len(flat) <= 1_000_000 else flat[:100_000]
                sf = sample.astype(np.float64, copy=False)
                finite = sf[np.isfinite(sf)]
                if len(finite) > 0:
                    info["stats"] = dict(
                        min=_safe_float(float(np.min(finite))),
                        max=_safe_float(float(np.max(finite))),
                        mean=_safe_float(float(np.mean(finite))),
                        std=_safe_float(float(np.std(finite))),
                    )
            elif np.issubdtype(arr.dtype, np.integer):
                sample = flat if len(flat) <= 1_000_000 else flat[:100_000]
                info["stats"] = dict(
                    min=int(np.min(sample)),
                    max=int(np.max(sample)),
                    mean=_safe_float(float(np.mean(sample))),
                    std=_safe_float(float(np.std(sample))),
                )
    except Exception:
        info["bytes"] = len(tensor.raw_data) if tensor.raw_data else 0
    return info


def _short_init_name(name, layer):
    pre = f"model.{layer}."
    return name[len(pre):] if name.startswith(pre) else name


def _format_rhs_and_cmt(op_type, arg_exprs, attrs, inp_infos, out_shape):
    extra = []
    cmt = ""
    if op_type in ("Conv", "ConvTranspose"):
        ks = attrs.get("kernel_shape")
        st = attrs.get("strides")
        pd = attrs.get("pads")
        gp = attrs.get("group", 1)
        if ks:
            extra.append(f"k={'×'.join(map(str, ks))}")
        if st and any(v != 1 for v in st):
            extra.append(f"s={st[0] if len(set(st)) == 1 else st}")
        if pd and any(v != 0 for v in pd):
            extra.append(f"p={pd[0] if len(set(pd)) == 1 else pd}")
        if gp and gp != 1:
            extra.append(f"g={gp}")
        w_shape = inp_infos[1]["shape"] if len(inp_infos) > 1 else None
        if ks and w_shape and len(w_shape) >= 2:
            if op_type == "Conv":
                cout, cin = w_shape[0], w_shape[1] * gp
            else:
                cin, cout = w_shape[0], w_shape[1] * gp
            parts = [f"{ks[0]}×{ks[1]}", f"{cin}→{cout}"]
            if op_type == "ConvTranspose" and st and any(v != 1 for v in st):
                parts.append(f"↑{st[0]}")
            elif st and any(v != 1 for v in st):
                parts.append(f"s{st[0]}")
            if gp and gp > 1 and gp == cin == cout:
                parts.append("dw")
            elif gp and gp > 1:
                parts.append(f"g{gp}")
            cmt = " ".join(parts)
    elif op_type in ("MaxPool", "AveragePool"):
        ks = attrs.get("kernel_shape")
        st = attrs.get("strides")
        if ks:
            extra.append(f"k={'×'.join(map(str, ks))}")
        if st:
            extra.append(f"s={st[0] if len(set(st)) == 1 else st}")
        if ks:
            cmt = f"{ks[0]}×{ks[1]}" + (f" s{st[0]}" if st and any(v != 1 for v in st) else "")
    elif op_type in ("Concat", "Split", "Softmax", "Flatten", "ArgMax", "TopK", "Gather", "ReduceMax", "ReduceSum"):
        if "axis" in attrs:
            extra.append(f"axis={attrs['axis']}")
            cmt = f"axis={attrs['axis']}"
        elif "axes" in attrs:
            extra.append(f"axes={attrs['axes']}")
            cmt = f"axes={attrs['axes']}"
    elif op_type == "Transpose":
        if "perm" in attrs:
            extra.append(f"perm={attrs['perm']}")
            cmt = f"perm={attrs['perm']}"
    elif op_type == "Resize":
        mode = attrs.get("mode")
        if mode:
            extra.append(f"mode='{mode}'")
            cmt = str(mode)
    elif op_type == "Gemm":
        w_shape = inp_infos[1]["shape"] if len(inp_infos) > 1 else None
        if w_shape and len(w_shape) == 2:
            tb = attrs.get("transB", 0)
            cin, cout = (w_shape[1], w_shape[0]) if tb else (w_shape[0], w_shape[1])
            cmt = f"{cin}→{cout}"
    elif op_type == "GridSample":
        mode = attrs.get("mode", "linear")
        extra.append(f"mode='{mode}'")
        cmt = str(mode)
    elif op_type == "LayerNormalization":
        if "axis" in attrs:
            cmt = f"axis={attrs['axis']}"
    elif op_type == "Cast":
        if "to" in attrs:
            dt = _dtype_name(attrs["to"])
            extra.append(f"to={dt}")
            cmt = dt

    rhs = f"onnx.{op_type}({', '.join(arg_exprs + extra)})"
    return rhs, cmt


def _normalize_onnx_path(onnx_name):
    """'/model.23/cv3.0/cv3.0.0/cv3.0.0.0/conv/Conv' -> 'model.23.cv3.0.0.0.conv'"""
    parts = [p for p in onnx_name.strip("/").split("/") if p]
    if not parts:
        return ""
    # Drop final op node segment (e.g. 'Conv', 'Mul_2', 'Add_1')
    scope = parts[:-1]
    clean = []
    for seg in scope:
        # Remove deduplication suffixes like m_1 -> m when not a numbered index
        seg_base = re.sub(r"_\d+$", "", seg)
        if clean and seg_base.startswith(clean[-1] + "."):
            clean[-1] = seg_base
        else:
            clean.append(seg_base)
    return ".".join(clean)


_ONNX_TO_PT_KINDS = {
    "Conv": {"conv"},
    "ConvTranspose": {"conv_transpose2d"},
    "Sigmoid": {"sigmoid", "conv"},
    "Relu": {"relu", "conv"},
    "Mul": {"mul", "conv", "silu"},
    "Add": {"add"},
    "Sub": {"sub"},
    "Div": {"div"},
    "Concat": {"cat"},
    "Split": {"split", "chunk"},
    "Slice": {"getitem", "split", "chunk", "slice"},
    "Reshape": {"view", "reshape", "unsqueeze", "flatten"},
    "Flatten": {"flatten", "view", "reshape"},
    "Transpose": {"transpose", "permute"},
    "MatMul": {"matmul", "linear"},
    "Gemm": {"linear", "matmul"},
    "Softmax": {"softmax"},
    "MaxPool": {"max_pool2d"},
    "AveragePool": {"avg_pool2d"},
    "GlobalAveragePool": {"adaptive_avg_pool2d", "mean"},
    "Resize": {"interpolate"},
    "LayerNormalization": {"layer_norm"},
    "GridSample": {"grid_sampler", "grid_sample"},
    "TopK": {"topk"},
    "Clip": {"clamp", "clip"},
    "Exp": {"exp"},
    "Log": {"log"},
    "ArgMax": {"argmax"},
}


def _map_pt_units(units, pt_units):
    """各 ONNX ノードに対応する PyTorch ユニット番号 (ptUnit) を対応付ける。"""
    if not pt_units:
        return

    # 1. Exact path lookups for Conv / ConvTranspose from initializer weight names
    by_base = {}
    by_op_path = {}
    for pu in pt_units:
        by_base.setdefault(pu["base"], []).append(pu["u"])
        for o in pu.get("ops", []):
            by_op_path.setdefault(o["path"], []).append(pu["u"])

    # Pass 1: exact weight-path match for Conv / ConvTranspose, and act/Sigmoid/Mul -> SiLU, Relu -> ReLU
    by_u = {pu["u"]: pu for pu in pt_units}
    conv_mod_path = {}
    assigned = [None] * len(units)
    for k, u in enumerate(units):
        op = u["onnxOp"]
        if op in ("Conv", "ConvTranspose"):
            wname = u["inputs"][1]["name"] if len(u["inputs"]) > 1 else ""
            mod_path = re.sub(r"\.(?:conv\.)?weight$", "", wname)
            conv_mod_path[k] = mod_path
            cands = by_base.get(mod_path) or by_op_path.get(re.sub(r"\.weight$", "", wname)) or []
            if cands:
                # BN-fused ONNX Conv corresponds numerically to F.batch_norm if present, otherwise Conv2d
                bn_cand = next((c for c in cands if by_u[c]["kind"] == "batch_norm"), None)
                conv_cand = next((c for c in cands if by_u[c]["kind"] in ("conv", "conv_transpose2d")), None)
                assigned[k] = bn_cand if bn_cand is not None else (conv_cand if conv_cand is not None else cands[0])
                continue
        if op in ("Sigmoid", "Mul") and "/act/" in u["onnxName"]:
            for s in u["srcs"]:
                mp = conv_mod_path.get(s)
                if mp and mp in by_base:
                    silu_cand = next((c for c in by_base[mp] if by_u[c]["kind"] == "silu"), None)
                    if silu_cand is not None:
                        assigned[k] = silu_cand
                        break
                if assigned[s] is not None and units[s]["onnxOp"] == "Conv":
                    assigned[k] = assigned[s]
                    break
        if op == "Relu":
            for s in u["srcs"]:
                mp = conv_mod_path.get(s)
                if mp and mp in by_base:
                    relu_cand = next((c for c in by_base[mp] if by_u[c]["kind"] == "relu"), None)
                    if relu_cand is not None:
                        assigned[k] = relu_cand
                        break

    # Pass 2: match remaining nodes by (kind compatibility, normalized path, output shape, sequential order)
    used_counts = {}
    for k, u in enumerate(units):
        if assigned[k] is not None:
            continue
        op = u["onnxOp"]
        # Final layer output -> last PyTorch unit if single output matches
        if u.get("isOut") and u["outputs"] and u["outputs"][0]["name"] == "output0":
            last_pu = pt_units[-1]
            if last_pu["out"] == u["out"]:
                assigned[k] = last_pu["u"]
                continue

        norm_path = _normalize_onnx_path(u["onnxName"])
        allowed = _ONNX_TO_PT_KINDS.get(op, {u["kind"]})

        # Candidate scoring
        best = None
        for pu in pt_units:
            score = 0
            if pu["kind"] in allowed:
                score += 10
            else:
                continue
            # Resize は出力形が完全一致する interpolate だけに対応させる。export 専用の最終 Resize
            # （yolo26-depth の 4 倍拡大など）が Head 途中の別の interpolate に化けるのを防ぎ、
            # 一致がなければ下のフォールバックで入力元（直前の演算）の対応を引き継がせる
            if op == "Resize" and pu["out"] != u["out"]:
                continue
            pbase = pu["base"]
            if pbase == norm_path:
                score += 8
            elif norm_path.startswith(pbase + ".") or pbase.startswith(norm_path + "."):
                score += 4
            if pu["out"] == u["out"]:
                score += 5
            elif isinstance(pu["out"], list) and isinstance(u["out"], list):
                if len(pu["out"]) == len(u["out"]):
                    score += 1
            # Prefer unused PyTorch units in order
            uc = used_counts.get(pu["u"], 0)
            key = (score, -uc, -pu["u"])
            if best is None or key > best[0]:
                best = (key, pu["u"])

        if best is not None:
            assigned[k] = best[1]
            used_counts[best[1]] = used_counts.get(best[1], 0) + 1
        else:
            # Fallback: inherit from primary intra-layer source if available
            for s in u["srcs"]:
                if assigned[s] is not None:
                    assigned[k] = assigned[s]
                    break

    for k, u in enumerate(units):
        u["ptUnit"] = assigned[k]


def extract_onnx_ops(onnx_path, pt_ops_path):
    om = onnx.load(str(onnx_path))
    try:
        om = shape_inference.infer_shapes(om)
    except Exception as e:
        print(f"  warning: shape inference partial failure: {e}")

    g = om.graph
    pt_ops = json.load(open(pt_ops_path, encoding="utf-8")) if pt_ops_path.exists() else {}

    # Collect tensor metadata (dtype, shape) from inputs, outputs, value_info, initializers
    tmeta = {}
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        dtype, shape = _vi_info(vi)
        tmeta[vi.name] = dict(dtype=dtype, shape=shape)

    inits = {}
    for t in g.initializer:
        info = _init_summary(t)
        inits[t.name] = info
        tmeta[t.name] = dict(dtype=info["dtype"], shape=info["shape"])

    graph_inputs = {vi.name for vi in g.input if vi.name not in inits}
    graph_outputs = {vi.name: idx for idx, vi in enumerate(g.output)}

    # Group nodes by top-level YOLO layer index (/model.<L>/...)
    layer_nodes = {}
    for node in g.node:
        m = re.match(r"^/model\.(\d+)/", node.name)
        if not m:
            raise RuntimeError(f"ONNX node without /model.<L>/ prefix: {node.op_type} {node.name}")
        L = int(m.group(1))
        layer_nodes.setdefault(L, []).append(node)

    # First pass: record producer (L, u_idx, out_sub_idx, total_outs) for every tensor
    producer = {}
    for L, nodes in sorted(layer_nodes.items()):
        for u_idx, node in enumerate(nodes):
            outs = [o for o in node.output if o]
            for oi, o in enumerate(outs):
                producer[o] = (L, u_idx, oi if len(outs) > 1 else None)

    head_idx = max(layer_nodes.keys())
    result = {}

    for L, nodes in sorted(layer_nodes.items()):
        units = []
        n_nodes = len(nodes)
        # Identify which node(s) produce the layer's final output
        for u_idx, node in enumerate(nodes):
            outs = [o for o in node.output if o]
            out_infos = []
            for o in outs:
                tm = tmeta.get(o, {})
                out_infos.append(dict(name=o, dtype=tm.get("dtype", "unknown"), shape=tm.get("shape")))

            out_shapes = [oi["shape"] for oi in out_infos]
            out_val = out_shapes[0] if len(out_shapes) == 1 else out_shapes

            is_graph_out = any(o in graph_outputs for o in outs)
            is_last_non_head = (L < head_idx and u_idx == n_nodes - 1)
            is_final = is_graph_out or is_last_non_head

            # Variable name on LHS
            if is_last_non_head:
                lhs = f"x{L}"
            elif is_graph_out:
                if len(graph_outputs) == 1:
                    lhs = f"x{L}"
                else:
                    gidx = next(graph_outputs[o] for o in outs if o in graph_outputs)
                    lhs = f"x{L}" if gidx == 0 else f"x{L}_{gidx}"
            elif len(outs) > 1:
                lhs = ", ".join(f"o{u_idx}_{k}" for k in range(len(outs)))
            else:
                lhs = f"o{u_idx}"

            srcs = []
            ext = []
            arg_exprs = []
            inp_infos = []
            params = 0

            for inp_name in node.input:
                if not inp_name:
                    continue
                tm = tmeta.get(inp_name, {})
                entry = dict(name=inp_name, dtype=tm.get("dtype", "unknown"), shape=tm.get("shape"))
                if inp_name in inits:
                    ini = inits[inp_name]
                    init_obj = dict(params=ini["params"], bytes=ini["bytes"])
                    if "stats" in ini:
                        init_obj["stats"] = ini["stats"]
                    entry["init"] = init_obj
                    params += ini["params"]
                    arg_exprs.append(_short_init_name(inp_name, L))
                elif inp_name in graph_inputs:
                    if "x" not in ext:
                        ext.append("x")
                    arg_exprs.append("x")
                elif inp_name in producer:
                    pL, pu_idx, poi = producer[inp_name]
                    if pL == L:
                        if pu_idx not in srcs:
                            srcs.append(pu_idx)
                        arg_exprs.append(f"o{pu_idx}" if poi is None else f"o{pu_idx}_{poi}")
                    else:
                        ev = f"x{pL}"
                        if ev not in ext:
                            ext.append(ev)
                        arg_exprs.append(ev)
                else:
                    arg_exprs.append(inp_name)
                inp_infos.append(entry)

            attrs = {a.name: _extract_attr(a) for a in node.attribute}
            rhs, cmt = _format_rhs_and_cmt(node.op_type, arg_exprs, attrs, inp_infos, out_val)

            unit = dict(
                u=u_idx,
                kind=node.op_type.lower(),
                onnxOp=node.op_type,
                onnxName=node.name,
                srcs=srcs,
                ext=ext,
                out=out_val,
                params=int(params),
                lhs=lhs,
                rhs=rhs,
                cmt=cmt,
                attrs=attrs,
                inputs=inp_infos,
                outputs=out_infos,
            )
            if is_final:
                unit["isOut"] = True
            units.append(unit)

        _map_pt_units(units, pt_ops.get(str(L), {}).get("units", []))
        result[str(L)] = dict(units=units)

    return result, len(g.node)


def run_model(model_id, onnx_override=None):
    cfg = MODELS[model_id]
    ddir = REPO_ROOT / cfg["data_dir"]
    ddir.mkdir(parents=True, exist_ok=True)
    out_path = ddir / "onnx_ops.json"
    pt_ops_path = ddir / "ops.json"

    if onnx_override:
        res, total = extract_onnx_ops(pathlib.Path(onnx_override), pt_ops_path)
    else:
        with tempfile.TemporaryDirectory() as td:
            pt = pathlib.Path(td) / cfg["weights"]
            shutil.copy(resolve_weights(cfg["weights"]), pt)
            cls = RTDETR if cfg.get("loader") == "rtdetr" else YOLO
            try:
                exported = cls(str(pt)).export(format="onnx", imgsz=cfg.get("imgsz", 640), simplify=True, verbose=False)
            except Exception as e:
                print(f"  [warn] simplify=True failed for {model_id} ({e}); retrying with simplify=False")
                exported = cls(str(pt)).export(format="onnx", imgsz=cfg.get("imgsz", 640), simplify=False, verbose=False)
            res, total = extract_onnx_ops(pathlib.Path(exported), pt_ops_path)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, separators=(",", ":"))
    print(f"ok {model_id:12s} -> {out_path.relative_to(REPO_ROOT)} ({out_path.stat().st_size // 1024} KB · {total} ONNX ops · {len(res)} layers)")


def main():
    ap = argparse.ArgumentParser(description="YOLO モデルの ONNX 原始演算グラフを抽出し onnx_ops.json を生成する")
    ap.add_argument("--model", choices=list(MODELS.keys()), default="yolo11")
    ap.add_argument("--all", action="store_true", help="全モデルをまとめて抽出")
    ap.add_argument("--onnx", default=None, help="既存の .onnx ファイルを直接指定（--model 単体時のみ）")
    args = ap.parse_args()

    if args.all:
        for mid in MODELS:
            run_model(mid)
    else:
        run_model(args.model, onnx_override=args.onnx)


if __name__ == "__main__":
    main()
