"""Search every plate for things that appear, vanish or cross between exposures: compact spots where the network's
three moments differ most. Writes data/passers.json and contact sheets (ghost | t=0 | t=1 | t=2)."""
import json, sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parents[1]))
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, torch
from hs.model import TriTime
from hs.plates import split, register
from scripts.export import balance
net = TriTime().cuda().eval(); net.load_state_dict(torch.load(sys.argv[1], map_location="cuda")["model"])


def load(n):
    try:
        x = balance(np.dstack(register(split(cv2.imread(f"data/plates_small/{n:05d}.jpg", 0)))))
        m = 22; x = cv2.resize(x[m:-m, m:-m], (384, 320), interpolation=cv2.INTER_AREA); return n, x.astype(np.float32)
    except Exception: return n, None


def run(b):
    z = torch.from_numpy(np.stack([x for _, x in b])).permute(0, 3, 1, 2).cuda()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        f = net.features(z); return torch.stack([net(z, torch.full((len(b),), float(t), device="cuda"), f)["rgb"].clamp(0, 1) for t in range(3)], 1).float().cpu().permute(0, 1, 3, 4, 2).numpy()


res, crops = [], {}
ids = sorted(int(p.stem) for p in Path("data/plates_small").glob("*.jpg"))
with ThreadPoolExecutor(4) as ex:
    for i in range(0, len(ids), 24):
        b = [r for r in ex.map(load, ids[i:i + 24]) if r[1] is not None]
        for (n, x), fr in zip(b, run(b)):
            g = [cv2.GaussianBlur(f.mean(2), (0, 0), 1.2) for f in fr]
            d = np.maximum(abs(g[0] - g[1]), abs(g[1] - g[2])); d[:40] = d[-64:] = 0; d[:, :40] = d[:, -40:] = 0   # archive labels sit near the edges
            local = cv2.GaussianBlur(np.clip(d - .12, 0, .5), (0, 0), 6)
            y, xx = np.unravel_index(local.argmax(), local.shape)
            s = float(local.max() / (local.mean() * 12 + .01))          # strong here, quiet elsewhere
            res.append(dict(id=n, score=round(s, 3), peak=round(float(local.max()), 4), x=round(xx / 384, 3), y=round(y / 320, 3)))
            a, c = int(np.clip(y - 36, 0, 320 - 72)), int(np.clip(xx - 36, 0, 384 - 72))
            crops[n] = np.hstack([cv2.resize((v[a:a + 72, c:c + 72] * 255).astype(np.uint8), (180, 180), interpolation=2) for v in (x, *fr)])
        if i % 480 == 0: print(i, flush=True)
res.sort(key=lambda r: -r["score"]); json.dump(res, open("data/passers.json", "w"))
for k in range(2):
    t = [cv2.putText(crops[r["id"]].copy(), str(r["id"]), (4, 18), 0, .55, (255, 255, 255), 2) for r in res[k * 30:(k + 1) * 30]]
    cv2.imwrite(f"/tmp/passers{k}.jpg", np.hstack([np.vstack(t[j::3]) for j in range(3)]))
print("FOUND", len(res))
