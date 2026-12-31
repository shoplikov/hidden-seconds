"""Export TriTime for the browser demo (fixed 1x3x256x352 input) and compare against PyTorch."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parents[1]))
import numpy as np, onnx, onnxruntime as ort, torch
from hs.model import TriTime


class Web(torch.nn.Module):
    def __init__(s, n): super().__init__(); s.n = n
    def forward(s, x, t): return s.n(x, t)["rgb"].clamp(0, 1)


net = TriTime().eval(); out = sys.argv[1]
if len(sys.argv) > 2: net.load_state_dict(torch.load(sys.argv[2], map_location="cpu")["model"])
x, t = torch.rand(1, 3, 256, 352), torch.tensor([.5])
torch.onnx.export(Web(net), (x, t), out, input_names=["x", "t"], output_names=["rgb"], opset_version=17, dynamo=False)
m = onnx.load(out); print("MB", round(Path(out).stat().st_size / 1e6, 1), sorted({n.op_type for n in m.graph.node}))
s = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
for v in (0., .5, 1., 1.7, 2.):
    a = s.run(None, dict(x=x.numpy(), t=np.float32([v])))[0]
    with torch.no_grad(): b = Web(net)(x, torch.tensor([v])).numpy()
    print(v, "max diff", float(np.abs(a - b).max()))
