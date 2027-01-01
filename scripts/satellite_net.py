"""Run the plate network, unchanged, on aircraft crops found by satellite.py. It never saw a satellite image in training.

  python scripts/satellite_net.py runs/main/last.pt      needs sat/out/satellite.json, adds ghost numbers to satellite_net.json
  python scripts/satellite_net.py runs/main/last.pt web/media/sat  S2C_32UMA_20260814_0_L2A:3 ...   also writes pictures
Ghost left: brightness of a ghost that stays where it should be gone, as a share of the original ghost.
Colour back: brightness the two missing colours gain where the plane really is, as a share of their own ghosts.
"""
import json, os, sys
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).parents[1]))
from hs.model import TriTime
W = Path(os.environ.get("SAT", "sat")) / "out"


def look(c):
    c = c.transpose(1, 2, 0).astype(np.float32); lo = np.percentile(c, .5, (0, 1)); hi = np.percentile(c, 99.6, (0, 1)) * 1.05
    x = np.clip((c - lo) / (hi - lo), 0, 1); m = np.median(x, (0, 1)); g = np.log(m.mean()) / np.log(np.clip(m, .05, .95))
    return (x ** (.75 * (1 + .6 * (g - 1)))).astype(np.float32)


def contrast(x, p, r=2):
    """Mean over the spot minus the median of a ring around it."""
    y, z = np.mgrid[:x.shape[0], :x.shape[1]]; d = np.hypot(y - p[0], z - p[1]); return float(x[d <= r].mean() - np.median(x[(d > 5) & (d < 9)]))


def run(net, x, dev):
    z = torch.from_numpy(x).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad():
        f = net.features(z); return [net(z, torch.tensor([t], device=dev), f)["rgb"][0].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() for t in (0., 1., 2.)]


if __name__ == "__main__":
    dev = os.environ.get("DEV", "cpu"); torch.set_num_threads(6)
    net = TriTime().to(dev).eval(); net.load_state_dict(torch.load(sys.argv[1], map_location=dev)["model"])
    if len(sys.argv) > 2:
        o = Path(sys.argv[2]); o.mkdir(parents=True, exist_ok=True)
        for s in sys.argv[3:]:
            i, n = s.split(":"); x = look(np.load(W / f"{i}.npz")["crops"][int(n)]); up = lambda v: cv2.resize((v.clip(0, 1) * 255).astype(np.uint8), (512, 512), interpolation=cv2.INTER_CUBIC)
            for k, v in zip(("ghost", "e0", "e1", "e2"), [x] + run(net, x, dev)): cv2.imwrite(str(o / f"{i}-{n}-{k}.webp"), up(v), [cv2.IMWRITE_WEBP_QUALITY, 86])
        sys.exit()
    out = []
    for r in json.loads((W / "satellite.json").read_text()):
        if r["hit"] is None: continue
        f = json.loads((W / f"{r['scene']}.json").read_text())["planes"][r["n"]]; x = look(np.load(W / f"{r['scene']}.npz")["crops"][r["n"]])
        p = np.array(f["px"]) - np.array(f["corner"]); y = run(net, x, dev); own = [contrast(x[..., j], p[j]) for j in range(3)]
        if min(own) < .03: continue
        # what the other two colours show at the same place, so bright ground is not counted as a ghost
        left = [contrast(y[k][..., j], p[j]) / own[j] for k in range(3) for j in range(3) if j != k]
        back = [(contrast(y[k][..., j], p[k]) - contrast(x[..., j], p[k])) / own[j] for k in range(3) for j in range(3) if j != k]
        out.append(dict(scene=r["scene"], n=r["n"], left=float(np.median(left)), back=float(np.median(back))))
    (W / "satellite_net.json").write_text(json.dumps(out)); L, B = (np.array([o[k] for o in out]) for k in ("left", "back"))
    print(len(out), "planes | ghost left median %.2f (quartiles %.2f %.2f) | colour back median %.2f (%.2f %.2f)" % (np.median(L), *np.percentile(L, (25, 75)), np.median(B), *np.percentile(B, (25, 75))))
