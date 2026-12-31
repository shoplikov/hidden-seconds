"""Turn plates into web media: 13 frames over t = 0..2, the three exposures, the usual ghosted composite, motion map.

python scripts/export.py --ids 713 933 --src data/plates_small --out web/media [--ckpt runs/main/last.pt]
Without --ckpt a classical optical-flow stand-in is used (preview quality, flagged in the JSON).
"""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parents[1]))
from hs.plates import split, register, structure
N = 13
q = lambda v: [cv2.IMWRITE_WEBP_QUALITY, v]


def balance(x):
    """Stretch each filter between its own black and white points, then pull midtones halfway to neutral."""
    c = int(min(x.shape[:2]) * .08); z = x[c:-c, c:-c]
    lo, hi = np.percentile(z, 0.5, (0, 1)), np.percentile(z, 99.7, (0, 1))
    x = np.clip((x - lo) / (hi - lo + 1e-4), 0, 1)
    m = np.median(x[c:-c, c:-c], (0, 1)); g = np.log(m.mean()) / np.log(np.clip(m, .05, .95))
    return x ** (1 + .6 * (g - 1))


def load(n, src, width):
    p = next(p for p in (Path(src) / f"{n:05d}.tif", Path(src) / f"{n:05d}.jpg") if p.exists())
    if p.suffix == ".tif":
        import tifffile
        a = tifffile.imread(p); a = a if a.ndim == 2 else a[..., 0]
    else: a = cv2.imread(str(p), 0)
    s = min(1, width * 1.12 / a.shape[1])
    if s < .98: a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    x = balance(np.dstack(register(split(a))))
    h, w = x.shape[:2]; m = int(min(h, w) * .055); x = x[m:-m, m:-m]
    h, w = (v // 32 * 32 for v in x.shape[:2]); return x[:h, :w].astype(np.float32)


def standin(x):
    f = lambda c: np.clip(structure(c) * 60, 0, 255).astype(np.uint8)
    d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); s = [f(x[..., i]) for i in range(3)]
    h, w = x.shape[:2]; gy, gx = np.mgrid[:h, :w].astype(np.float32)
    v = {0: d.calc(s[1], s[0], None) / -1, 2: d.calc(s[1], s[2], None)}; v[1] = (v[0] + v[2]) / 2
    v = {k: cv2.GaussianBlur(np.clip(a, -20, 20), (0, 0), 2) for k, a in v.items()}
    for t in map(float, np.linspace(0, 2, N)):
        yield t, np.dstack([cv2.remap(x[..., i], gx + np.float32(i - t) * v[i][..., 0], gy + np.float32(i - t) * v[i][..., 1], 1, borderMode=1) for i in range(3)]), v[1], 0.


def neural(x, ckpt, cache={}):
    import torch
    from hs.model import TriTime
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if "n" not in cache:
        cache["n"] = TriTime().to(dev).eval(); cache["n"].load_state_dict(torch.load(ckpt, map_location=dev)["model"])
    net = cache["n"]; z = torch.from_numpy(x).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad(), torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
        f = net.features(z)
        for t in map(float, np.linspace(0, 2, N)):
            o = net(z, torch.tensor([t], device=dev, dtype=torch.float32), f)
            v = o["flow"][0].view(3, 2, *z.shape[-2:]).mean(0).permute(1, 2, 0).float().cpu().numpy()
            yield t, o["rgb"][0].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy(), v, float((o["gate"] > .5).float().mean())


def speed_map(v, x):
    m = np.linalg.norm(v, axis=2); m = cv2.GaussianBlur(m, (0, 0), 3); top = max(np.percentile(m, 99), 1.5)
    hsv = np.dstack([((np.arctan2(v[..., 1], v[..., 0]) + np.pi) * 90 / np.pi) % 180, np.full_like(m, 190), np.full_like(m, 255)]).astype(np.uint8)
    a = np.clip(m / top, 0, 1) ** .7 * 235
    return np.dstack([cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), a.astype(np.uint8)])


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--ids", type=int, nargs="+"); a.add_argument("--src", default="data/plates_full")
    a.add_argument("--out", default="web/media"); a.add_argument("--ckpt"); a.add_argument("--width", type=int, default=1280); a = a.parse_args()
    res = {}
    for n in a.ids:
        x = load(n, a.src, a.width); o = Path(a.out) / f"{n:05d}"; o.mkdir(parents=True, exist_ok=True); h, w = x.shape[:2]
        u8 = lambda z: (np.clip(z, 0, 1) * 255 + .5).astype(np.uint8)
        cv2.imwrite(str(o / "ghost.webp"), u8(x), q(84))
        for i in range(3): cv2.imwrite(str(o / f"e{i}.webp"), u8(x[..., i]), q(80))
        strip, gates = [], []
        for k, (t, f, v, g) in enumerate(neural(x, a.ckpt) if a.ckpt else standin(x)):
            cv2.imwrite(str(o / f"f{k:02d}.webp"), u8(f), q(84)); gates.append(g)
            strip.append(cv2.resize(u8(f), (320, round(320 * h / w)), interpolation=cv2.INTER_AREA))
            if k == N // 2: cv2.imwrite(str(o / "speed.webp"), speed_map(v, x), q(80)); sp = np.linalg.norm(v, axis=2) / w * 100
        cv2.imwrite(str(o / "sprite.webp"), np.hstack(strip), q(76))
        res[n] = dict(id=n, w=w, h=h, frames=N, speed=round(float(np.percentile(sp, 95)), 3), repaired=round(float(np.mean(gates)), 4), preview=not a.ckpt)
        print(n, res[n], flush=True)
    j = Path(a.out) / "media.json"; old = json.loads(j.read_text()) if j.exists() else {}
    old.update({str(k): v for k, v in res.items()}); j.write_text(json.dumps(old, indent=1))
