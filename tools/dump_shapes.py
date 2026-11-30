import json, torch
from ultralytics.nn.tasks import DetectionModel
m = DetectionModel("yolo11n.yaml", verbose=False).eval()
x = torch.zeros(1,3,640,640); y=[]; out=[]
for layer in m.model[:-1]:
    inp = x if layer.f==-1 else ([x if j==-1 else y[j] for j in layer.f] if isinstance(layer.f,list) else y[layer.f])
    x = layer(inp)
    out.append(dict(i=layer.i, f=layer.f, type=layer.type.split('.')[-1], params=sum(p.numel() for p in layer.parameters()), shape=list(x.shape)))
    y.append(x)
d=m.model[-1]; out.append(dict(i=d.i,f=d.f,type="Detect",params=sum(p.numel() for p in d.parameters())))
with torch.no_grad(): r=m(torch.zeros(1,3,640,640))
print("final", r[0].shape if isinstance(r,(list,tuple)) else type(r))
for o in out: print(json.dumps(o))
print(sum(p.numel() for p in m.parameters()))
