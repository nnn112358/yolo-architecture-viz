"""YOLO11n データ抽出スクリプト群の共通ヘルパー。"""
import base64, os, pathlib
import cv2, numpy as np, torch
import ultralytics
from ultralytics import RTDETR, YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.nn.modules import block as blk
try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    from ultralytics.utils.ops import non_max_suppression

from models import MODEL_NAV_ORDER, MODELS

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
WEIGHTS_DIR = REPO_ROOT / "weights"
DOCS_DIR = REPO_ROOT / "docs"
DEFAULT_IMAGE = ASSETS_DIR / "test.jpg"


def fuse_for_inference(model, fuse=True):
    """ultralytics の predict()/export と同じく Conv+BN 融合と SPPF export パスを適用する。"""
    if fuse:
        model = model.fuse(verbose=False)
        # RTDETRDecoder.input_proj 等の nn.Sequential(Conv2d, BatchNorm2d) も推論用に融合
        for m in model.modules():
            if isinstance(m, torch.nn.Sequential) and len(m) == 2 and isinstance(m[0], torch.nn.Conv2d) and isinstance(m[1], torch.nn.BatchNorm2d):
                m[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(m[0], m[1])
                m[1] = torch.nn.Identity()
    for m in model.modules():
        if isinstance(m, blk.SPPF):
            m.export = True
    return model


def resolve_weights(weights="yolo11n.pt"):
    """weights/ 配下に重みファイルがあればそちらを優先して返す。"""
    p = pathlib.Path(weights)
    if p.exists():
        return str(p)
    wp = WEIGHTS_DIR / p.name
    if wp.exists():
        return str(wp)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    return str(wp)


def load_model_and_sample(weights="yolo11n.pt", image_path=None, imgsz=640, loader=None, in_ch=None):
    """YOLO / RT-DETR モデルと letterbox 済みサンプル画像テンソルを返す（1ch グレースケール自動対応）。"""
    cls = RTDETR if (loader == "rtdetr" or "rtdetr" in str(weights).lower()) else YOLO
    wrapper = cls(resolve_weights(weights))
    model = wrapper.model.float().eval()
    if getattr(wrapper, "names", None):
        model.names = wrapper.names
    if in_ch is None:
        in_ch = 3
        for mod in model.model[0].modules():
            if isinstance(mod, torch.nn.Conv2d):
                in_ch = int(mod.in_channels)
                break
    p = pathlib.Path(image_path) if image_path else DEFAULT_IMAGE
    if not p.exists():
        p = pathlib.Path(os.path.dirname(ultralytics.__file__)) / "assets" / "bus.jpg"
    img0 = cv2.imread(str(p))
    if img0 is None:
        raise FileNotFoundError(f"画像を読み込めませんでした: {p}")
    img = LetterBox((imgsz, imgsz), auto=False)(image=img0)  # imgsz x imgsz BGR
    if in_ch == 1:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        x = torch.from_numpy(gray.copy())[None, None].float() / 255
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        x = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1)[None].float() / 255
    return model, img0, img, x, p.name


def b64(buf, mime):
    return f"data:{mime};base64," + base64.b64encode(buf).decode()


def jpg(im, q=80):
    return b64(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes(), "image/jpeg")


def png_gray(a, maxside):
    a = np.asarray(a, np.float32)
    lo, hi = np.percentile(a, 1), np.percentile(a, 99.5)
    norm = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
    h, w = norm.shape
    if max(h, w) > maxside:
        norm = cv2.resize(norm, (maxside, maxside), interpolation=cv2.INTER_AREA)
    return b64(cv2.imencode(".png", (norm * 255).astype(np.uint8))[1].tobytes(), "image/png")


def png_cam(a, maxside, hi=None):
    a = np.asarray(a, np.float32)
    mx = float(a.max())
    if mx <= 1e-12:
        return None
    scale = float(hi) if hi is not None else max(float(np.percentile(a, 99.5)), mx * 0.35)
    norm = np.clip(a / (scale + 1e-8), 0, 1) ** 0.5
    h, w = norm.shape
    if max(h, w) > maxside:
        norm = cv2.resize(norm, (maxside, maxside), interpolation=cv2.INTER_AREA)
    return b64(cv2.imencode(".png", (norm * 255).astype(np.uint8))[1].tobytes(), "image/png")


def run_layers(model, x, retain_grad=False):
    """Head 手前（L0〜LN-2）までの順伝播を実行し、各層の出力リストを返す。"""
    ys, t = [], x
    for m in model.model[:-1]:
        if m.f == -1:
            inp = t
        elif isinstance(m.f, list):
            inp = [t if j == -1 else (ys[len(ys) + j] if j < 0 else ys[j]) for j in m.f]
        else:
            inp = ys[len(ys) + m.f] if m.f < 0 else ys[m.f]
        t = m(inp)
        if retain_grad:
            t.retain_grad()
        ys.append(t)
    return ys


def decode_detections(pred, names, nc=None, conf_thres=0.25, iou_thres=0.7, keep_extra=False):
    """モデル出力 (1, 4+nc+extra, 8400) から候補・NMS 後の箱・クラス別最大確信度順を返す。"""
    while isinstance(pred, (list, tuple)):
        pred = pred[0]
    raw = pred[0]
    nc = int(nc) if nc is not None else len(names)
    scores = raw[4:4 + nc]
    cmax, carg = scores.max(0)
    keep = (cmax > conf_thres).nonzero().flatten()
    cands = []
    for a in keep.tolist():
        cxw, cyw, w, h = raw[:4, a].tolist()
        cands.append(dict(
            xyxy=[round(cxw - w / 2, 1), round(cyw - h / 2, 1), round(cxw + w / 2, 1), round(cyw + h / 2, 1)],
            conf=round(float(cmax[a]), 3),
            cls=int(carg[a]),
        ))
    dets = non_max_suppression(pred, conf_thres=conf_thres, iou_thres=iou_thres, nc=nc)[0]
    boxes = []
    for d in dets:
        b = dict(
            xyxy=[round(float(v), 1) for v in d[:4]],
            conf=round(float(d[4]), 3),
            cls=int(d[5]),
            name=names[int(d[5])],
        )
        if keep_extra and len(d) > 6:
            b["_extra"] = d[6:].tolist()
        boxes.append(b)
    cls_max, _ = scores.max(1)
    det_cls = list(dict.fromkeys(b["cls"] for b in boxes))
    class_order = det_cls + [int(c) for c in torch.argsort(-cls_max).tolist() if int(c) not in det_cls]
    return pred, scores, cls_max, cands, boxes, class_order


def decode_obb_detections(raw_out, names, nc=None, conf_thres=0.25, iou_thres=0.7):
    """OBB / OBB26 の出力 (1, 4+nc+1, A) から回転矩形候補・NMS 後回転矩形・クラス順を返す。"""
    import math
    pred = raw_out[0] if isinstance(raw_out, tuple) else raw_out
    if isinstance(pred, tuple):
        pred = pred[0]
    if nc is None:
        nc = len(names)
    scores = pred[0, 4:4 + nc]        # (nc, A)
    angles = pred[0, 4 + nc]          # (A,) radians
    cls_max, _ = scores.max(1)
    mc, mi = scores.max(0)

    def _xywhr_to_xyxy(cx, cy, w, h, ang):
        ca, sa = abs(math.cos(ang)), abs(math.sin(ang))
        hw, hh = (w * ca + h * sa) / 2.0, (w * sa + h * ca) / 2.0
        return [round(cx - hw, 1), round(cy - hh, 1), round(cx + hw, 1), round(cy + hh, 1)]

    cands = []
    for k in torch.where(mc > conf_thres)[0].tolist():
        cx, cy, bw, bh = pred[0, :4, k].tolist()
        ang = float(angles[k])
        cands.append(dict(
            xyxy=_xywhr_to_xyxy(cx, cy, bw, bh, ang),
            xywhr=[round(cx, 1), round(cy, 1), round(bw, 1), round(bh, 1), round(ang, 4)],
            conf=round(float(mc[k]), 3), cls=int(mi[k]),
        ))

    nms = non_max_suppression(pred, conf_thres=conf_thres, iou_thres=iou_thres, nc=nc, rotated=True)[0]
    boxes = []
    for row in nms:
        cx, cy, bw, bh, cf, cl, ang = row[:7].tolist()
        boxes.append(dict(
            xyxy=_xywhr_to_xyxy(cx, cy, bw, bh, ang),
            xywhr=[round(cx, 1), round(cy, 1), round(bw, 1), round(bh, 1), round(ang, 4)],
            angleDeg=round(math.degrees(ang), 1),
            conf=round(cf, 3), cls=int(cl), name=names[int(cl)],
        ))

    det_cls = list(dict.fromkeys(b["cls"] for b in boxes))
    class_order = det_cls + [int(c) for c in torch.argsort(-cls_max).tolist() if int(c) not in det_cls]
    return pred, scores, angles, cls_max, cands, boxes, class_order


def r4(v):
    return float(f"{float(v):.4g}")


_r4 = r4


def tensor_stats(a):
    a = np.asarray(a, np.float32)
    h, e = np.histogram(a, 24)
    return dict(min=r4(a.min()), max=r4(a.max()), mean=r4(a.mean()), std=r4(a.std()),
                hist=h.tolist(), range=[r4(e[0]), r4(e[-1])])


stats_of = tensor_stats


def nparams(m):
    return int(sum(p.numel() for p in m.parameters()))


_mod_params = nparams


def pack_stage(sid, branch, title, op, path, code, desc, tensor, params, mean_mode="abs"):
    """Head ステージの特徴マップ・代表チャンネル・統計情報を統一形式でパックする。"""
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
        stats=tensor_stats(a),
    )


def _pack_fn_tensor(t, max_mean=64, max_ch=48, same_as_stage=False):
    """関数単位の中間テンソル（(1, C, H, W) または (C, H, W)）を可視化データにまとめる。"""
    if same_as_stage:
        return dict(sameAsStage=True)
    a = t[0].detach().float().numpy() if t.ndim == 4 else t.detach().float().numpy()
    if a.ndim == 4:  # e.g. (4, 16, H, W) -> flatten leading dims
        a = a.reshape(-1, a.shape[-2], a.shape[-1])
    C, H, W = a.shape
    std = a.reshape(C, -1).std(1)
    top = np.argsort(-std)[:min(4, C)]
    return dict(
        mean=png_gray(np.abs(a).mean(0), min(H, max_mean)),
        ch=[dict(idx=int(c), img=png_gray(a[int(c)], min(H, max_ch))) for c in top],
        stats=tensor_stats(a),
    )


def _wshape(m):
    parts = []
    for k, p in m.named_parameters(recurse=False):
        parts.append(f"{k}:{tuple(p.shape)}")
    return ", ".join(parts)


def conv_stage_code(out_var, in_var, mod_expr, mod, padding=0, groups=1, comment=""):
    """Ultralytics Conv / DWConv のステージ代表コード文字列を生成する（BN 融合有無に自動追従）。"""
    extra = []
    if padding:
        extra.append(f"padding={padding}")
    if groups != 1:
        extra.append(f"groups={groups}")
    ex = (", " + ", ".join(extra)) if extra else ""
    cmt = f"  # {comment}" if comment else ""
    if hasattr(mod, "bn"):
        return f"{out_var} = F.silu(F.batch_norm(F.conv2d({in_var}, {mod_expr}.conv.weight{ex}), {mod_expr}.bn)){cmt}"
    bias = f", {mod_expr}.conv.bias" if mod.conv.bias is not None else ""
    return f"{out_var} = F.silu(F.conv2d({in_var}, {mod_expr}.conv.weight{bias}{ex})){cmt}"


def funcs_conv(mod, x_in, path, in_var="x"):
    """Ultralytics Conv / DWConv を PyTorch 関数ステップに分解して実測する（BN 融合時は F.conv2d → F.silu）。"""
    c = mod.conv
    has_bn = hasattr(mod, "bn")
    k = c.kernel_size[0]
    s = c.stride[0]
    p = c.padding[0]
    g = c.groups
    args = [in_var, f"{path}.conv.weight"]
    if c.bias is not None:
        args.append(f"{path}.conv.bias")
    if s != 1:
        args.append(f"stride={s}")
    if p != 0:
        args.append(f"padding={p}")
    if g != 1:
        args.append(f"groups={g}")
    conv_kind = f"DWConv {k}×{k}" if g > 1 else f"Conv {k}×{k}"

    if not has_bn:
        with torch.no_grad():
            y0 = c(x_in)
            y1 = mod.act(y0.clone())  # inplace=True で y0 を上書きしないよう clone()
        return [
            dict(
                op="F.conv2d", label=f"F.conv2d ({k}×{k}{' dw' if g > 1 else ''})", fam="conv",
                path=f"{path}.conv", mod=repr(c), weights=_wshape(c),
                inShape=list(x_in.shape), outShape=list(y0.shape), params=_mod_params(c),
                code=f"y0 = F.conv2d({', '.join(args)})",
                desc=f"{conv_kind} 畳み込み（推論用に学習時の BatchNorm を重み・バイアスへ融合済み）。SiLU 活性化前の出力。",
                **_pack_fn_tensor(y0),
            ),
            dict(
                op="F.silu", label="F.silu", fam="ff",
                path=f"{path}.act", mod="SiLU()", weights="",
                inShape=list(y0.shape), outShape=list(y1.shape), params=0,
                code="y1 = F.silu(y0)  # y0 * torch.sigmoid(y0)",
                desc="SiLU（Swish）活性化関数。負の領域を滑らかに 0 付近（最小 -0.278）へ押しつぶし、正の反応を通す。",
                **_pack_fn_tensor(y1, same_as_stage=True),
            ),
        ]

    with torch.no_grad():
        y0 = c(x_in)
        y1 = mod.bn(y0)
        y2 = mod.act(y1.clone())  # inplace=True で y1 を上書きしないよう clone()
    return [
        dict(
            op="F.conv2d", label=f"F.conv2d ({k}×{k}{' dw' if g > 1 else ''})", fam="conv",
            path=f"{path}.conv", mod=repr(c), weights=_wshape(c),
            inShape=list(x_in.shape), outShape=list(y0.shape), params=_mod_params(c),
            code=f"y0 = F.conv2d({', '.join(args)})",
            desc=f"{conv_kind} 畳み込み（bias=False）。まだ BatchNorm や活性化を通っていない生の内積出力。",
            **_pack_fn_tensor(y0),
        ),
        dict(
            op="F.batch_norm", label="F.batch_norm", fam="structure",
            path=f"{path}.bn", mod=f"BatchNorm2d({mod.bn.num_features}, eps={mod.bn.eps})", weights=_wshape(mod.bn),
            inShape=list(y0.shape), outShape=list(y1.shape), params=_mod_params(mod.bn),
            code=f"y1 = F.batch_norm(y0, {path}.bn.running_mean, {path}.bn.running_var, weight, bias, eps={mod.bn.eps})",
            desc="チャンネルごとの平均・分散で正規化し、学習済みの γ (weight) と β (bias) でスケール・シフトする。負の値も含む。",
            **_pack_fn_tensor(y1),
        ),
        dict(
            op="F.silu", label="F.silu", fam="ff",
            path=f"{path}.act", mod="SiLU()", weights="",
            inShape=list(y1.shape), outShape=list(y2.shape), params=0,
            code="y2 = F.silu(y1)  # y1 * torch.sigmoid(y1)",
            desc="SiLU（Swish）活性化関数。負の領域を滑らかに 0 付近（最小 -0.278）へ押しつぶし、正の反応を通す。",
            **_pack_fn_tensor(y2, same_as_stage=True),
        ),
    ]


def funcs_conv2d(mod, x_in, path, in_var="x", desc_extra=""):
    """単体の nn.Conv2d（BN・SiLU なし）を F.conv2d として記録する。"""
    with torch.no_grad():
        y = mod(x_in)
    k = mod.kernel_size[0]
    return [dict(
        op="F.conv2d", label=f"F.conv2d ({k}×{k}, bias)", fam="conv",
        path=path, mod=repr(mod), weights=_wshape(mod),
        inShape=list(x_in.shape), outShape=list(y.shape), params=_mod_params(mod),
        code=f"y = F.conv2d({in_var}, {path}.weight, {path}.bias)",
        desc=f"最終射影の {k}×{k} 畳み込み（bias=True、BatchNorm・SiLU なし）。{desc_extra}",
        **_pack_fn_tensor(y, same_as_stage=True),
    )]


def funcs_convt(mod, x_in, path, in_var="x"):
    """nn.ConvTranspose2d を F.conv_transpose2d として記録する。"""
    with torch.no_grad():
        y = mod(x_in)
    k, s = mod.kernel_size[0], mod.stride[0]
    return [dict(
        op="F.conv_transpose2d", label=f"F.conv_transpose2d ({k}×{k} s{s})", fam="conv",
        path=path, mod=repr(mod), weights=_wshape(mod),
        inShape=list(x_in.shape), outShape=list(y.shape), params=_mod_params(mod),
        code=f"y = F.conv_transpose2d({in_var}, {path}.weight, {path}.bias, stride={s})",
        desc=f"学習可能な転置畳み込みで縦横を {s} 倍（{x_in.shape[2]}×{x_in.shape[3]} → {y.shape[2]}×{y.shape[3]}）に拡大する。",
        **_pack_fn_tensor(y, same_as_stage=True),
    )]


def funcs_direct_box(b2, stride, head_idx=23):
    """YOLO26 (reg_max=1, DFL なし) の直接 4 辺距離 → dist2bbox デコードを関数レベルに分解する。"""
    with torch.no_grad():
        B, C, H, W = b2.shape
        lt, rb = b2.chunk(2, dim=1)  # (1, 2, H, W) each
        gy, gx = torch.meshgrid(torch.arange(H, dtype=torch.float32) + 0.5, torch.arange(W, dtype=torch.float32) + 0.5, indexing="ij")
        anc = torch.stack([gx, gy], dim=0).unsqueeze(0)  # (1, 2, H, W)
        x1y1 = anc - lt
        x2y2 = anc + rb
        wh = (x2y2 - x1y1) * float(stride)
    return [
        dict(
            op="nn.Identity", label="DFL なし (Identity)", fam="structure",
            path=f"model.{head_idx}.dfl", mod="Identity()  # reg_max=1", weights="",
            inShape=list(b2.shape), outShape=list(b2.shape), params=0,
            code="dist = b2  # DFL (softmax 16 ビン) を使わず 4ch (l,t,r,b) をそのまま距離として使う",
            desc="YOLO26 では DFL を廃止し、cv2.2 の 4 チャンネル出力をそのままアンカー中心からの 4 辺距離（左・上・右・下）として扱う。",
            **_pack_fn_tensor(b2),
        ),
        dict(
            op="Tensor.chunk / sub / add", label="anchor ∓ (l,t,r,b) × s", fam="router",
            path=f"model.{head_idx} (dist2bbox)", mod=f"dist2bbox(stride={stride})", weights=f"anchors:(2, {H*W})",
            inShape=list(b2.shape), outShape=list(b2.shape), params=0,
            code=f"x1y1 = anchor - lt; x2y2 = anchor + rb; xywh = cat((x1y1+x2y2)/2, x2y2-x1y1) * {stride}",
            desc=f"各マス中心座標から (左, 上) を引き、(右, 下) を足して stride={stride} 倍することで 640×640 画像上のバウンディングボックスを得る。",
            mean=png_gray(wh[0].mean(0).numpy(), min(H, 64)),
            ch=[dict(idx=k, img=png_gray(wh[0, k].numpy(), min(H, 48))) for k in range(2)],
            stats=tensor_stats(wh.numpy()),
        ),
    ]


def funcs_dfl(b2, dfl_mod, stride, head_idx=23):
    """DFL（64ch → 4辺距離）を Tensor.view → Tensor.softmax → F.conv2d(固定重み 0..15) に分解する。"""
    with torch.no_grad():
        B, C, H, W = b2.shape
        y0 = b2.view(B, 4, 16, H, W)
        y1 = y0.softmax(dim=2)
        bins = torch.arange(16, dtype=torch.float32).view(1, 1, 16, 1, 1)
        y2 = (y1 * bins).sum(dim=2)
        prob_peak = y1[0].max(dim=1).values  # (4, H, W) 各辺分布のピーク鋭さ
    return [
        dict(
            op="Tensor.view", label="Tensor.view (4×16)", fam="structure",
            path=f"model.{head_idx}.dfl", mod="view(1, 4, 16, H, W)", weights="",
            inShape=list(b2.shape), outShape=list(y0.shape), params=0,
            code=f"y0 = b2.view(1, 4, 16, {H}, {W})  # 4 辺 × 16 段階ビン",
            desc="64 チャンネルを「左・上・右・下の 4 辺 × 0〜15 の 16 ビン」の 5 次元テンソルに並べ替える（値そのものは不変）。",
            **_pack_fn_tensor(b2),
        ),
        dict(
            op="Tensor.softmax", label="Tensor.softmax (dim=2)", fam="attention",
            path=f"model.{head_idx}.dfl", mod="softmax(dim=2)", weights="",
            inShape=list(y0.shape), outShape=list(y1.shape), params=0,
            code="y1 = y0.softmax(dim=2)  # 16 ビンの確率分布 (合計=1)",
            desc="各辺の 16 ビンを確率分布に変換する。マップは各辺分布の最大確率（ピークが鋭く確信が高いほど明るい）。",
            mean=png_gray(prob_peak.mean(0).numpy(), min(H, 64)),
            ch=[dict(idx=k, img=png_gray(prob_peak[k].numpy(), min(H, 48))) for k in range(4)],
            stats=tensor_stats(y1.numpy()),
        ),
        dict(
            op="F.conv2d", label="F.conv2d (固定重み 0..15)", fam="router",
            path=f"model.{head_idx}.dfl.conv", mod=repr(dfl_mod.conv), weights="weight:(1, 16, 1, 1) [0..15 固定]",
            inShape=list(y1.shape), outShape=list(y2.shape), params=_mod_params(dfl_mod),
            code=f"dist = F.conv2d(y1.transpose(1,2), weight=[0..15])  # ×{stride} で px",
            desc=f"固定重み [0, 1, …, 15] との内積で各辺の期待値（マス単位の距離）を求める。stride={stride} 倍するとピクセル距離になる。",
            **_pack_fn_tensor(y2, same_as_stage=True),
        ),
    ]


def funcs_sigmoid(logits, nc, head_idx=23):
    """Class 枝の torch.sigmoid を関数レベルで記録する。"""
    with torch.no_grad():
        y = logits.sigmoid()
    return [dict(
        op="torch.sigmoid", label=f"torch.sigmoid ({nc}ch)", fam="output",
        path=f"model.{head_idx} (post)", mod="torch.sigmoid", weights="",
        inShape=list(logits.shape), outShape=list(y.shape), params=0,
        code="probs = torch.sigmoid(logits)  # 1 / (1 + exp(-x))",
        desc=f"{nc} クラスそれぞれの生ロジットを独立に 0〜1 の確信度に変換する（多ラベル対応のため softmax ではなく sigmoid）。",
        **_pack_fn_tensor(y, same_as_stage=True),
    )]


def funcs_obb_angle(a2, head_idx=23):
    """OBB / OBB26 の角度デコード (sigmoid - 0.25) * pi を PyTorch 関数ステップとして記録する。"""
    import math
    with torch.no_grad():
        s = a2.sigmoid()
        ang = (s - 0.25) * math.pi
    return [
        dict(
            op="torch.sigmoid", label="torch.sigmoid (1ch)", fam="output",
            path=f"model.{head_idx}.angle", mod="torch.sigmoid", weights="",
            inShape=list(a2.shape), outShape=list(s.shape), params=0,
            code="s = torch.sigmoid(a2)  # 0〜1 へ圧縮",
            desc="生の角度ロジットを 0〜1 の範囲に圧縮する。",
            **_pack_fn_tensor(s),
        ),
        dict(
            op="Tensor.sub / mul", label="(s - 0.25) × π", fam="attention",
            path=f"model.{head_idx}.angle", mod="sub(0.25) * pi", weights="",
            inShape=list(s.shape), outShape=list(ang.shape), params=0,
            code="angle = (s - 0.25) * math.pi  # [-π/4, 3π/4] = [-45°, +135°]",
            desc="0〜1 を [-45°, +135°]（[-π/4, 3π/4] rad）の回転角へ線形写像し、斜め物体の向きを表す。",
            **_pack_fn_tensor(ang, same_as_stage=True),
        ),
    ]


def funcs_kpts_decode(k2, stride, head_idx=23, direct_offset=False):
    """Pose Head の kpts_decode (51ch → 17×(x,y,vis)) を PyTorch 関数レベルに分解して実測する。"""
    with torch.no_grad():
        B, C, H, W = k2.shape
        y0 = k2.view(B, 17, 3, H, W)
        gy, gx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
        if direct_offset:
            anc = torch.stack([gx + 0.5, gy + 0.5], dim=0).view(1, 1, 2, H, W)
            xy_grid = y0[:, :, :2] + anc
            xy_norm = torch.sqrt(y0[0, :, 0] ** 2 + y0[0, :, 1] ** 2)
            off_op, off_lbl, off_mod = "Tensor.add", "xy + anchor (Pose26)", "add(anchors)"
            off_code = "xy_grid = y0[:, :, :2] + anchors  # Pose26 直接オフセット"
            off_desc = "YOLO26 Pose26 は (dx, dy) を 2 倍せず直接アンカー中心座標に足してグリッド座標を得る（マップはオフセット距離の大きさ）。"
        else:
            anc = torch.stack([gx, gy], dim=0).view(1, 1, 2, H, W)
            xy_grid = y0[:, :, :2] * 2.0 + anc
            xy_norm = torch.sqrt((y0[0, :, 0] * 2.0) ** 2 + (y0[0, :, 1] * 2.0) ** 2)
            off_op, off_lbl, off_mod = "Tensor.mul / add", "xy*2 + anchor - 0.5", "mul(2.0) + (anchors - 0.5)"
            off_code = "xy_grid = y0[:, :, :2] * 2.0 + (anchors - 0.5)"
            off_desc = "予測オフセット (dx, dy) を 2 倍して各アンカー座標に足し、グリッド上の関節座標に変換する（マップはオフセット距離の大きさ）。"
        xy_px = xy_grid * float(stride)
        vis = y0[:, :, 2].sigmoid()
    return [
        dict(
            op="Tensor.view", label="Tensor.view (17×3)", fam="structure",
            path=f"model.{head_idx}.kpts_decode", mod=f"view(1, 17, 3, {H}, {W})", weights="",
            inShape=list(k2.shape), outShape=list(y0.shape), params=0,
            code=f"y0 = k2.view(1, 17, 3, {H}, {W})  # 17 関節 × (dx, dy, vis_logit)",
            desc="51 チャンネルを COCO 17 関節 × 3 成分（x オフセット, y オフセット, 可視ロジット）に構造化する。",
            **_pack_fn_tensor(k2),
        ),
        dict(
            op=off_op, label=off_lbl, fam="ff",
            path=f"model.{head_idx}.kpts_decode", mod=off_mod, weights=f"anchors:(2, {H*W})",
            inShape=[B, 17, 2, H, W], outShape=list(xy_grid.shape), params=0,
            code=off_code, desc=off_desc,
            mean=png_gray(xy_norm.mean(0).numpy(), min(H, 64)),
            ch=[dict(idx=k, img=png_gray(xy_norm[k].numpy(), min(H, 48))) for k in [0, 5, 7, 9]],
            stats=tensor_stats(xy_grid.numpy()),
        ),
        dict(
            op="Tensor.mul", label=f"xy * stride ({stride})", fam="ff",
            path=f"model.{head_idx}.kpts_decode", mod=f"mul({stride})", weights=f"strides:(1, {H*W})",
            inShape=list(xy_grid.shape), outShape=list(xy_px.shape), params=0,
            code=f"xy_px = xy_grid * {stride}  # 640×640 画像座標へ変換",
            desc=f"グリッド座標を stride={stride} 倍して 640×640 入力画像上のピクセル座標 (x, y) を得る。",
            mean=png_gray(xy_px[0, :, 0].mean(0).numpy(), min(H, 64)),
            ch=[dict(idx=k, img=png_gray(xy_px[0, k, 0].numpy(), min(H, 48))) for k in [0, 5, 7, 9]],
            stats=tensor_stats(xy_px.numpy()),
        ),
        dict(
            op="torch.sigmoid", label="torch.sigmoid (可視)", fam="output",
            path=f"model.{head_idx}.kpts_decode", mod="torch.sigmoid", weights="",
            inShape=[B, 17, H, W], outShape=list(vis.shape), params=0,
            code="vis = torch.sigmoid(y0[:, :, 2])  # 17 関節の可視確信度 (0〜1)",
            desc="17 関節それぞれの可視性ロジットに Sigmoid を掛けて 0〜1 の信頼度に変換する（0.25 以上で骨格を描画）。",
            **_pack_fn_tensor(vis, same_as_stage=True),
        ),
    ]
