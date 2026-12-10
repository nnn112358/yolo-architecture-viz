"""YOLO / RT-DETR の順伝播で実際に呼ばれる全 PyTorch 演算を省略なしで記録し、ops.json に書き出す。

- TorchFunctionMode で torch / Tensor の関数呼び出しを捕まえる
- フォワードフックの動的コールスタックから実行中の nn.Module パス（共有 ReLU/SiLU 含む）を正確に解決する
- 出力テンソルを追跡して DAG を構築し、in-place 演算（ReLU/SiLU/Dropout 等）も入力元を正確に保持する
- Conv2d・SiLU を含むすべての PyTorch 演算を 1 演算 1 ノードで展開表示する
- ultralytics の推論（predict / export）と同じく、トレース前に model.fuse() で Conv+BN を融合し、
  RepConv / RepVGGDW を再パラメータ化する（--no-fuse で融合前の BatchNorm 付きの構造をトレース）
"""
import argparse, base64, json, linecache, os, pathlib, re, sys
import cv2, numpy as np, torch
import ultralytics
from torch.overrides import TorchFunctionMode
from ultralytics.nn.modules import block as blk

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import MODELS, REPO_ROOT, fuse_for_inference, load_model_and_sample

ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default=None)
ap.add_argument("out_vals", nargs="?", default=None)
ap.add_argument("--model", choices=list(MODELS.keys()), default="yolo11")
ap.add_argument("--no-fuse", action="store_true", help="model.fuse() を呼ばず、BatchNorm を残したままトレースする")
args = ap.parse_args()

cfg = MODELS[args.model]
ddir = REPO_ROOT / cfg["data_dir"]
OUT = pathlib.Path(args.out) if args.out else (ddir / "ops.json")
OUT_VALS = pathlib.Path(args.out_vals) if args.out_vals else (ddir / "units.json")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT_VALS.parent.mkdir(parents=True, exist_ok=True)
ROOT = os.path.dirname(ultralytics.__file__)
model, _, _, X, _ = load_model_and_sample(cfg["weights"], imgsz=cfg.get("imgsz", 640), loader=cfg.get("loader"), in_ch=cfg.get("in_ch"))
model = fuse_for_inference(model, fuse=not args.no_fuse)
HEAD_IDX = len(model.model) - 1

stack = []
names = {m: n for n, m in model.named_modules()}
for m in model.modules():
    m.register_forward_pre_hook(lambda m, a: stack.append(m))
    m.register_forward_hook(lambda m, a, o: stack.pop() and None)  # 戻り値を返すと出力が差し替わるので None

SKIP = {"__get__", "__set__", "dim", "size", "numel", "__len__", "__iter__", "__getitem__", "__format__", "__bool__", "__index__",
        "__hash__", "__eq__", "__ne__", "is_floating_point", "_has_compatible_shallow_copy_type", "device", "dtype", "shape",
        "requires_grad", "is_contiguous", "__repr__", "__torch_function__", "__setstate__", "__reduce_ex__", "tolist", "item"}

def shp(v):
    if isinstance(v, torch.Tensor): return list(v.shape)
    if isinstance(v, (list, tuple)):
        s = [shp(x) for x in v]; s = [x for x in s if x is not None]
        return s or None
    return None

def tensors(v):
    if isinstance(v, torch.Tensor): yield v
    elif isinstance(v, (list, tuple)):
        for x in v: yield from tensors(x)

def fname(func):
    n = getattr(func, "__name__", str(func)); q = getattr(func, "__qualname__", n); mod = getattr(func, "__module__", "") or ""
    if q.startswith(("TensorBase.", "Tensor.")) or "_TensorBase" in q: return "Tensor." + n.strip("_")
    if "functional" in mod: return "F." + n
    return "torch." + n

def frames():
    """呼び出し元の ultralytics のソース行（内側から）。tasks.py の層ループは除く。"""
    out, f = [], sys._getframe(2)
    while f and len(out) < 2:
        fn = f.f_code.co_filename
        if fn.startswith(ROOT) and not fn.endswith("nn/tasks.py"):
            rel = os.path.relpath(fn, ROOT)
            if not out or out[-1][0] != rel:
                out.append((rel, f.f_lineno, linecache.getline(fn, f.f_lineno).strip()))
        f = f.f_back
    return out

ops, producer, keep = [], {}, []

def enc(v):
    """引数を、あとでコードに書き直せる形で覚える"""
    if isinstance(v, torch.Tensor):
        if id(v) in producer: return ["ref", *producer[id(v)]]
        if id(v) == id(X): return ["x"]
        if id(v) in tnames: return ["p", tnames[id(v)]]
        return ["const", list(v.shape)]
    if isinstance(v, (list, tuple)):
        if any(isinstance(t, torch.Tensor) for t in v): return ["seq", [enc(t) for t in v]]
        return ["lit", list(v) if isinstance(v, list) else tuple(v)]
    return ["lit", v]

def resolve_path():
    """現在のフォワード呼び出しスタックから正確なモジュールパスを解決する（共有 ReLU/SiLU 等にも対応）。"""
    cur_path = names[stack[0]]
    for prev, cur in zip(stack, stack[1:]):
        found = None
        for attr, child in prev._modules.items():
            if child is cur:
                found = f"{cur_path}.{attr}" if cur_path else attr
                break
        cur_path = found if found is not None else names[cur]
    return cur_path


class Rec(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        n = fname(func)
        short = n.split(".")[-1]
        # Skip no-op float() on float32 tensors, but record real dtype casts (e.g. int64 -> float32 in RT-DETR)
        if short == "float" and args and isinstance(args[0], torch.Tensor) and args[0].dtype == torch.float32:
            return func(*args, **kwargs)
        out = func(*args, **kwargs)
        if short in SKIP or not stack: return out
        # Tensor.__setitem__ mutates args[0] in-place and returns None (e.g. Pose kpts_decode slice writes)
        is_setitem = (short == "setitem" and len(args) >= 3 and isinstance(args[0], torch.Tensor))
        eff_out = args[0] if is_setitem else out
        o = shp(eff_out)
        if o is None: return out
        mod = stack[-1]
        path = resolve_path()
        parts = path.split(".")
        if len(parts) < 2 or parts[0] != "model": return out
        srcs = []
        for t in tensors(list(args) + list(kwargs.values())):
            if id(t) in producer and producer[id(t)][0] not in srcs: srcs.append(producer[id(t)][0])
        # in-place 演算で id(out) == id(in) になるため、producer 更新前に引数をエンコードする
        enc_args = [enc(a) for a in args]
        enc_kw = {k: enc(v) for k, v in kwargs.items()}
        idx = len(ops)
        outs = list(tensors(eff_out))
        saved_outs = [t.detach().clone() for t in outs]
        for k, t in enumerate(outs): producer[id(t)] = (idx, k if len(outs) > 1 else None); keep.append(t)
        fr = frames()
        leaf = len(list(mod.children())) == 0
        if n == "F.multi_head_attention_forward":
            p_cnt = sum(p.numel() for p in mod.parameters())
        elif leaf and n in ("torch.conv2d", "torch.conv_transpose2d", "F.batch_norm", "F.linear", "torch.linear", "F.layer_norm"):
            p_cnt = sum(p.numel() for p in mod.parameters(recurse=False))
        else:
            p_cnt = 0
        ops.append(dict(_t=saved_outs, i=idx, layer=int(parts[1]), path=path, mod=type(mod).__name__, op=n, srcs=srcs, nout=len(outs),
                        args=enc_args, kw=enc_kw,
                        ins=[s for s in (shp(a) for a in args) if s is not None], out=o,
                        repr=repr(mod) if leaf else None,
                        params=p_cnt,
                        code=dict(file=fr[0][0], line=fr[0][1], text=fr[0][2]) if fr else None,
                        site=dict(file=fr[1][0], line=fr[1][1], text=fr[1][2]) if len(fr) > 1 else None))
        return out

with torch.no_grad():
    model(X)  # 1 回目でアンカー等をキャッシュさせ、2 回目を記録する
    # パラメータ・バッファ・モジュールが持つテンソル属性（Detect.anchors など）の名前
    tnames = {}
    for mn, mod in model.named_modules():
        for k, v in list(vars(mod).items()) + list(mod._parameters.items()) + list(mod._buffers.items()):
            if isinstance(v, torch.Tensor) and id(v) not in tnames: tnames[id(v)] = f"{mn}.{k}"
    with Rec(): model(X)

# ---------- 層ごとの全 PyTorch 演算を 1 演算 1 ノードで構築 ----------
by_op, layers = {}, {}
for o in ops:
    L = o["layer"]; units = layers.setdefault(L, [])
    base = o["path"].rsplit(".", 1)[0]
    srcs, ext = [], []
    for s in o["srcs"]:
        q = by_op[s]
        if q[0] == L: srcs.append(q[1])
        else: ext.append(f"x{q[0]}")
    if any(a[0] == "x" for a in o["args"]): ext.append("x")
    srcs = sorted(set(srcs), key=srcs.index); ext = sorted(set(ext), key=ext.index)
    kind = "conv" if o["op"] == "torch.conv2d" else o["op"].split(".")[-1]
    u = dict(u=len(units), kind=kind, base=base if kind in ("conv", "batch_norm", "silu", "relu") else o["path"], srcs=srcs, ext=ext, ops=[o], out=o["out"], params=o["params"])
    units.append(u); by_op[o["i"]] = (L, u["u"])

# ---------- 各ユニットを PyTorch の 1 行に書き直す ----------
last_unit = {L: len(us) - 1 for L, us in layers.items()}
def var(L, u, k=None):
    base = f"x{L}" if u == last_unit[L] else f"t{u}"
    return base if k is None else f"{base}_{k}"

def lit(v):
    if isinstance(v, slice):
        s = "" if v.start is None else str(v.start)
        e = "" if v.stop is None else str(v.stop)
        st = "" if v.step is None else f":{v.step}"
        return f"{s}:{e}{st}"
    if v is Ellipsis: return "..."
    if isinstance(v, float): return f"{v:.4g}"
    if isinstance(v, tuple): return "(" + ", ".join(lit(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    if isinstance(v, list): return "[" + ", ".join(lit(x) for x in v) + "]"
    return repr(v)

def fmt(a, L):
    t = a[0]
    if t == "ref":
        L2, u2 = by_op[a[1]]
        if L2 != L: return f"x{L2}"
        return var(L, u2, a[2])
    if t == "x": return "x"
    if t == "p":
        n = a[1]; pre = f"model.{L}."
        return n[len(pre):] if n.startswith(pre) else n
    if t == "const": return "const" + lit(tuple(a[1]))
    if t == "seq": return "[" + ", ".join(fmt(b, L) for b in a[1]) + "]"
    return lit(a[1])

DROP = {"training", "momentum", "eps", "dilation", "ceil_mode", "return_indices", "antialias", "recompute_scale_factor", "align_corners"}
BINOP = {"add": "+", "sub": "-", "mul": "*", "div": "/", "matmul": "@"}

def conv_rhs(u, L):
    c = u["ops"][0]; a = c["args"]
    inp, w = fmt(a[0], L), fmt(a[1], L)
    extra = []
    if a[2][0] != "lit" or a[2][1] is not None: extra.append(fmt(a[2], L))           # bias
    s, p, g = a[3][1], a[4][1], a[6][1]
    if tuple(s) != (1, 1): extra.append(f"stride={s[0] if s[0] == s[1] else lit(tuple(s))}")
    if tuple(p) != (0, 0): extra.append(f"padding={p[0] if p[0] == p[1] else lit(tuple(p))}")
    if g != 1: extra.append(f"groups={g}")
    r = f"F.conv2d({', '.join([inp, w] + extra)})"
    for o in u["ops"][1:]:
        if o["op"] == "F.batch_norm":
            bn = fmt(o["args"][1], L).rsplit(".", 1)[0]  # cv1.bn.running_mean → cv1.bn
            r = f"F.batch_norm({r}, {bn})"
        elif o["op"] == "F.silu": r = f"F.silu({r})"
    k = re.search(r"kernel_size=\((\d+), (\d+)\)", c["repr"]); cin = re.search(r"^Conv2d\((\d+), (\d+)", c["repr"])
    cm = f"{k[1]}×{k[2]} {cin[1]}→{cin[2]}" + (" s2" if tuple(s) == (2, 2) else "") + (" depthwise" if g > 1 else "")
    return r, cm

def rhs(u, L):
    if u["kind"] == "conv": return conv_rhs(u, L)
    o = u["ops"][0]; a = [fmt(x, L) for x in o["args"]]
    if o["op"] == "Tensor.setitem" and len(a) >= 3:
        return f"{a[0]}[{a[1].strip('()')}] = {a[2]}", "slice assign"
    if o["op"] == "Tensor.getitem" and len(a) >= 2:
        return f"{a[0]}[{a[1].strip('()')}]", ""
    if o["op"] == "F.batch_norm" and len(a) >= 2:
        bn = a[1].rsplit(".", 1)[0]
        ch = o["out"][1] if isinstance(o["out"], list) and len(o["out"]) > 1 else ""
        return f"F.batch_norm({a[0]}, {bn})", (f"{ch}ch" if ch else "")
    kw = [f"{k}={fmt(v, L)}" for k, v in o["kw"].items() if k not in DROP and not (v[0] == "lit" and v[1] is None)]
    ns, name = o["op"].split(".")
    if ns == "Tensor":
        if name in BINOP and len(a) == 2: return f"{a[0]} {BINOP[name]} {a[1]}", ""
        return f"{a[0]}.{name}({', '.join(a[1:] + kw)})", ""
    return f"{ns}.{name}({', '.join(a + kw)})", ""

for L, units in layers.items():
    for u in units:
        r, cm = rhs(u, L)
        n = u["ops"][-1]["nout"]
        u["lhs"] = ", ".join(var(L, u["u"], k) for k in range(n)) if n > 1 else var(L, u["u"])
        u["rhs"] = r; u["cmt"] = cm
        for o in u["ops"]:
            for k in ("i", "layer", "srcs", "args", "kw", "nout"): o.pop(k)
        u["_t"] = u["ops"][-1]["_t"]
        for o in u["ops"]: o.pop("_t")

# ---------- 層ごとの仕様（yaml の引数を実際のチャンネル数で書いたもの） ----------
def spec(i, m):
    t = type(m).__name__
    if t == "Conv": c = m.conv; return f"Conv({c.in_channels}→{c.out_channels}, k={c.kernel_size[0]}, s={c.stride[0]})"
    if t == "SCDown": return f"SCDown({m.cv1.conv.in_channels}→{m.cv2.conv.out_channels}, k={m.cv2.conv.kernel_size[0]}, s={m.cv2.conv.stride[0]})"
    if t == "AConv": c = m.cv1.conv; return f"AConv({c.in_channels}→{c.out_channels}, k={c.kernel_size[0]}, s={c.stride[0]})"
    if t == "ADown": return f"ADown({m.cv1.conv.in_channels * 2}→{m.cv1.conv.out_channels + m.cv2.conv.out_channels}, s=2)"
    if t == "MaxPool2d": return f"MaxPool2d(k={m.kernel_size}, s={m.stride})"
    if t == "ZeroPad2d": return f"ZeroPad2d({m.padding})"
    if t == "C3": return f"C3({m.cv1.conv.in_channels}→{m.cv3.conv.out_channels}, n={len(m.m)})"
    if t == "C2f": return f"C2f({m.cv1.conv.in_channels}→{m.cv2.conv.out_channels}, n={len(m.m)})"
    if t == "C2fCIB": return f"C2fCIB({m.cv1.conv.in_channels}→{m.cv2.conv.out_channels}, n={len(m.m)})"
    if t == "C3k2":
        c3k = isinstance(m.m[0], blk.C3k); c2 = m.cv2.conv.out_channels
        return f"C3k2({m.cv1.conv.in_channels}→{c2}, n={len(m.m)}, c3k={c3k}, e={m.c / c2:g})"
    if t == "A2C2f":
        has_a2 = isinstance(m.m[0], torch.nn.Sequential)
        area = m.m[0][0].attn.area if has_a2 and hasattr(m.m[0][0], "attn") else None
        return f"A2C2f({m.cv1.conv.in_channels}→{m.cv2.conv.out_channels}, n={len(m.m)}, a2={has_a2}" + (f", area={area}" if area else "") + ")"
    if t == "DWConv": c = m.conv; return f"DWConv({c.in_channels}→{c.out_channels}, k={c.kernel_size[0]}, s={c.stride[0]})"
    if t == "HGStem": return f"HGStem(3→{m.stem4.conv.out_channels}, s=4)"
    if t == "HGBlock":
        c0 = m.m[0].conv1.conv if hasattr(m.m[0], "conv1") else m.m[0].conv
        return f"HGBlock({c0.in_channels}→{m.ec.conv.out_channels}, n={len(m.m)})"
    if t == "AIFI": return f"AIFI(d={m.ma.embed_dim}, heads={m.ma.num_heads}, cm={m.fc1.out_features})"
    if t == "RepC3": return f"RepC3({m.cv1.conv.in_channels}→{m.cv1.conv.out_channels}, n={len(m.m)})"
    if t == "Classify": return f"Classify({m.conv.conv.in_channels}→{m.conv.conv.out_channels}→{m.linear.out_features})"
    if t == "Depth": return f"Depth(ch=({', '.join(str(p.conv.in_channels) for p in m.proj)})→1)"
    if t == "SemanticSegment": return f"SemanticSegment(nc={m.classifier[1].out_channels}, ch=({m.classifier[0].conv.in_channels}, {m.aux_head[0].conv.in_channels}))"
    if t == "RTDETRDecoder": return f"RTDETRDecoder(nc={m.nc}, queries={m.num_queries}, layers={m.num_decoder_layers})"
    if t == "ELAN1": return f"ELAN1({m.cv1.conv.in_channels}→{m.cv4.conv.out_channels})"
    if t == "RepNCSPELAN4": return f"RepNCSPELAN4({m.cv1.conv.in_channels}→{m.cv4.conv.out_channels})"
    if t == "SPPF": return f"SPPF({m.cv1.conv.in_channels}→{m.cv2.conv.out_channels}, k={m.m.kernel_size})"
    if t == "SPPELAN": return f"SPPELAN({m.cv1.conv.in_channels}→{m.cv5.conv.out_channels})"
    if t == "C2PSA": return f"C2PSA({m.cv1.conv.in_channels}→{m.cv2.conv.out_channels}, n={len(m.m)})"
    if t == "PSA": return f"PSA({m.cv1.conv.in_channels}→{m.cv2.conv.out_channels})"
    if t == "Upsample": return f"nn.Upsample(scale_factor={m.scale_factor:g}, mode='{m.mode}')"
    if t == "Concat": return f"Concat(dim={m.d})"
    if t in ("Detect", "v10Detect"):
        return f"{t}(nc={m.nc}, ch=({', '.join(str(c[0].conv.in_channels) for c in m.cv2)}), reg_max={m.reg_max})"
    if t in ("OBB", "OBB26"):
        return f"{t}(nc={m.nc}, ne={m.ne}, reg_max={m.reg_max}, ch=({', '.join(str(c[0].conv.in_channels) for c in m.cv2)}))"
    if t in ("Segment", "Segment26", "YOLOESegment", "YOLOESegment26"):
        return f"{t}(nc={m.nc}, nm={m.nm}, npr={m.npr}, reg_max={m.reg_max}, ch=({', '.join(str(c[0].conv.in_channels) for c in m.cv2)}))"
    if t in ("Pose", "Pose26"):
        return f"{t}(nc={m.nc}, kpt_shape={tuple(m.kpt_shape)}, reg_max={m.reg_max}, ch=({', '.join(str(c[0].conv.in_channels) for c in m.cv2)}))"
    return t

# ---------- 各ユニットの実際の出力を小さな画像にする ----------
def png(a, w, h):
    a = np.asarray(a, np.float32); lo, hi = np.percentile(a, 1), np.percentile(a, 99.5)
    a = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
    if a.shape != (h, w): a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if a.shape[0] >= h and a.shape[1] >= w else cv2.INTER_NEAREST)
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", (a * 255).astype(np.uint8))[1].tobytes()).decode()

def r4(v): return float(f"{v:.4g}")
SPATIAL = {320, 160, 112, 80, 56, 40, 28, 20, 14, 7}
def visual(t):
    a = t.detach().float().numpy()
    if a.size == 0:
        return dict(kind="mat", min=0.0, max=0.0, mean=0.0, std=0.0, hist=[0]*24, range=[0.0, 0.0], rows=1, cols=1, img=png(np.zeros((1, 1), np.float32), 10, 10))
    st = dict(min=r4(a.min()), max=r4(a.max()), mean=r4(a.mean()), std=r4(a.std()))
    h, e = np.histogram(a, 24); st["hist"] = h.tolist(); st["range"] = [r4(e[0]), r4(e[-1])]
    if a.ndim == 4 and a.shape[0] == 1 and a.shape[2] == a.shape[3] and a.shape[2] in SPATIAL:
        C, H = a.shape[1], a.shape[2]
        top = np.argsort(-a.reshape(C, -1).std(1))[:4]
        return dict(kind="map", **st, mean_img=png(np.abs(a[0]).mean(0), min(H, 64), min(H, 64)),
                    ch=[dict(idx=int(c), img=png(a[0, c], min(H, 48), min(H, 48))) for c in top])
    m = a.reshape(-1, a.shape[-1]) if a.ndim >= 2 else a.reshape(1, -1)
    R, Cn = m.shape
    return dict(kind="mat", **st, rows=R, cols=Cn, img=png(m, min(Cn, 200), max(min(R, 100), 10)))

vals = {}
for L, units in sorted(layers.items()):
    vals[str(L)] = []
    compact = len(units) > 120  # RT-DETR Decoder のような巨大層は HTML 容量を抑える
    for u in units:
        ts = u.pop("_t")
        if (u["u"] == len(units) - 1 and L < HEAD_IDX) or (compact and u["u"] < len(units) - 1 and u["kind"] not in ("conv", "batch_norm", "silu", "relu", "linear", "softmax", "sigmoid")):
            vals[str(L)].append(None); continue
        vals[str(L)].append([visual(t) for t in ts[:3]])
json.dump(vals, open(OUT_VALS, "w"), separators=(",", ":"))
print(OUT_VALS, os.path.getsize(OUT_VALS) // 1024, "KB")

res = {}
for L, units in sorted(layers.items()):
    m = model.model[L]
    res[str(L)] = dict(spec=spec(L, m), f=m.f, type=type(m).__name__, units=units)
json.dump(res, open(OUT, "w"), ensure_ascii=False, separators=(",", ":"))
total = sum(u["params"] for us in layers.values() for u in us)
print(cfg["title"], "->", OUT, OUT.stat().st_size // 1024, "KB ·", len(ops), "ops ·", sum(len(v) for v in layers.values()), "units · params", total, "/", sum(p.numel() for p in model.parameters()))
