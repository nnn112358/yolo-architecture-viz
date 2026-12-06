"""ブラウザ用に、全中間層・検出ヘッドの生出力・C2PSA の注意行列も出力する ONNX を書き出す。"""
import pathlib, sys, torch
import ultralytics.nn.modules.block as blk
from ultralytics import YOLO

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import DOCS_DIR, resolve_weights

DOCS_DIR.mkdir(parents=True, exist_ok=True)
OUT = sys.argv[1] if len(sys.argv) > 1 else str(DOCS_DIR / "yolo11n_viz.onnx")
model = YOLO(resolve_weights("yolo11n.pt")).model.float().eval()
store = []

def attn_forward(self, x):  # Attention.forward と同じ計算に、注意行列の保存を足したもの
    B, C, H, W = x.shape; N = H * W
    q, k, v = self.qkv(x).view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split([self.key_dim, self.key_dim, self.head_dim], dim=2)
    attn = ((q * self.scale).transpose(-2, -1) @ k).softmax(dim=-1)
    store.append(attn)
    x = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
    return self.proj(x)
blk.Attention.forward = attn_forward

class Viz(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x):
        store.clear(); ys = []; t = x
        for layer in self.m.model[:-1]:
            inp = t if layer.f == -1 else ([t if j == -1 else ys[j] for j in layer.f] if isinstance(layer.f, list) else ys[layer.f])
            t = layer(inp); ys.append(t)
        det = self.m.model[-1]; feats = [ys[j] for j in det.f]
        boxes = [det.cv2[i](f) for i, f in enumerate(feats)]
        clss = [det.cv3[i](f) for i, f in enumerate(feats)]
        pred = det([f.clone() for f in feats]); pred = pred[0] if isinstance(pred, (list, tuple)) else pred
        return (*ys, *boxes, *clss, store[0][0], pred)

names = [f"L{i}" for i in range(23)] + ["box0", "box1", "box2", "cls0", "cls1", "cls2", "attn", "pred"]
torch.onnx.export(Viz(model), torch.zeros(1, 3, 640, 640), OUT, input_names=["images"], output_names=names, opset_version=17, dynamo=False)
print("wrote", OUT)
