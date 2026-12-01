"""YOLO11n の順伝播で実際に呼ばれる PyTorch 演算を記録し、層ごとの「中身」を ops.json に書き出す。

- TorchFunctionMode で torch / Tensor の関数呼び出しを捕まえる
- フォワードフックで、その時点で実行中の nn.Module（model.2.m.0.cv1.conv など）を対応付ける
- 出力テンソルを覚えておき、各演算の入力がどの演算の出力かをたどってデータの流れ（DAG）を作る
- Conv2d → BatchNorm2d → SiLU の 3 つ組は、ultralytics の Conv モジュール 1 個としてまとめる
"""
import json, linecache, os, sys
import torch
import ultralytics
from torch.overrides import TorchFunctionMode
from ultralytics import YOLO

OUT = sys.argv[1] if len(sys.argv) > 1 else "ops.json"
ROOT = os.path.dirname(ultralytics.__file__)
model = YOLO("yolo11n.pt").model.float().eval()

stack = []
names = {m: n for n, m in model.named_modules()}
for m in model.modules():
    m.register_forward_pre_hook(lambda m, a: stack.append(m))
    m.register_forward_hook(lambda m, a, o: stack.pop() and None)  # 戻り値を返すと出力が差し替わるので None

SKIP = {"__get__", "__set__", "dim", "size", "numel", "__len__", "__iter__", "__getitem__", "__format__", "__bool__", "__index__",
        "__hash__", "__eq__", "__ne__", "is_floating_point", "_has_compatible_shallow_copy_type", "device", "dtype", "shape",
        "requires_grad", "is_contiguous", "__repr__", "__torch_function__", "__setstate__", "__reduce_ex__", "tolist", "item", "float"}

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
    if q.startswith(("TensorBase.", "Tensor.")) or "_TensorBase" in q: return "Tensor." + n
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
class Rec(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        n = fname(func)
        if n.split(".")[-1] in SKIP or not stack: return out
        o = shp(out)
        if o is None: return out
        mod = stack[-1]
        path = names[mod]
        if type(mod).__name__ == "SiLU" and len(stack) > 1: path = names[stack[-2]] + ".act"  # 共有インスタンスなので親で呼ぶ
        parts = path.split(".")
        if len(parts) < 2 or parts[0] != "model": return out
        srcs = []
        for t in tensors(list(args) + list(kwargs.values())):
            if id(t) in producer and producer[id(t)] not in srcs: srcs.append(producer[id(t)])
        idx = len(ops)
        for t in tensors(out): producer[id(t)] = idx; keep.append(t)
        fr = frames()
        leaf = len(list(mod.children())) == 0
        ops.append(dict(i=idx, layer=int(parts[1]), path=path, mod=type(mod).__name__, op=n, srcs=srcs,
                        ins=[s for s in (shp(a) for a in args) if s is not None], out=o,
                        repr=repr(mod) if leaf else None,
                        params=sum(p.numel() for p in mod.parameters(recurse=False)) if leaf and n in ("torch.conv2d", "F.batch_norm") else 0,
                        code=dict(file=fr[0][0], line=fr[0][1], text=fr[0][2]) if fr else None,
                        site=dict(file=fr[1][0], line=fr[1][1], text=fr[1][2]) if len(fr) > 1 else None))
        return out

x = torch.zeros(1, 3, 640, 640)
with torch.no_grad():
    model(x)  # 1 回目でアンカー等をキャッシュさせ、2 回目を記録する
    with Rec(): model(x)

# 層ごとの「ユニット」にまとめる
by_op, layers = {}, {}
for o in ops:
    L = o["layer"]; units = layers.setdefault(L, [])
    p = by_op.get(o["srcs"][0]) if o["srcs"] else None
    prev = units[p[1]] if p and p[0] == L else None
    base = o["path"].rsplit(".", 1)[0]
    # BatchNorm / SiLU が同じ Conv の conv2d の直後に来たらまとめる
    if prev and prev["kind"] == "conv" and o["op"] in ("F.batch_norm", "F.silu") and prev["base"] == base and len(o["srcs"]) == 1:
        prev["ops"].append(o); prev["out"] = o["out"]; prev["params"] += o["params"]
        by_op[o["i"]] = (L, prev["u"]); continue
    srcs = []
    for s in o["srcs"]:
        q = by_op.get(s)
        srcs.append(q[1] if q and q[0] == L else -1)
    srcs = sorted(set(srcs), key=srcs.index)
    kind = "conv" if o["op"] == "torch.conv2d" else o["op"].split(".")[-1]
    u = dict(u=len(units), kind=kind, base=base if kind == "conv" else o["path"], srcs=srcs or [-1], ops=[o], out=o["out"], params=o["params"])
    units.append(u); by_op[o["i"]] = (L, u["u"])

for L, units in layers.items():
    for u in units:
        for o in u["ops"]:
            for k in ("i", "layer", "srcs"): o.pop(k)
json.dump({str(k): v for k, v in sorted(layers.items())}, open(OUT, "w"), ensure_ascii=False, separators=(",", ":"))
total = sum(u["params"] for us in layers.values() for u in us)
print(OUT, os.path.getsize(OUT) // 1024, "KB ·", len(ops), "ops ·", sum(len(v) for v in layers.values()), "units · params", total, "/", sum(p.numel() for p in model.parameters()))
for L in (2, 10, 23):
    print(L, [(u["u"], u["kind"], u["srcs"]) for u in layers[L]])
