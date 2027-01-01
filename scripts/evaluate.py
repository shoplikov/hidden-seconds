"""Benchmark TriTime checkpoints against hs.baselines on the held-out clips (rows with test=true).

python scripts/evaluate.py --ckpts ours=runs/main/last.pt noflow=runs/noflow/last.pt --out web/data/metrics.json
Options: --limit N (N clips, drawn in a fixed random order), --data DIR (holds clips.json and clips/),
--methods (baselines to run), --strips DIR (default: strips/ next to --out), --bs, --seed, --boot.
The first checkpoint is "ours" in comparisons and strips. Pretrained RAFT and AlexNet (LPIPS) weights
are downloaded on first use.

Protocol. Each clip has five true colour frames at t = 0, .5, 1, 1.5, 2. The input is one channel of the
frames at t = 0, 1, 2 (blue, green, red). No tone jitter. Two conditions: "clean" and "degraded"
(hs.degrade.damage, seeded per clip, identical for all methods and devices). The target is always clean.
PSNR, SSIM (11x11 Gaussian, sigma 1.5) and LPIPS(alex) are computed per image (one clip at one time) and
then averaged over images. "moving" uses only pixels where the target at t=0 and t=2 differs by more
than 12/255 (mean over channels); clips with fewer than 64 such pixels are left out of it. LPIPS is a
whole-image measure, so "moving" has none. Gap = seconds between exposures of the MODERN source video
(known there; it says nothing about the plates).

metrics.json
  rows      [{name, label, psnr, ssim, lpips,            clean input, all five times
              kind: "baseline"|"model",
              clean: {S: {psnr, ssim, lpips, psnr_ci, ssim_ci, lpips_ci, n}}, degraded: {same}}]
              S = overall | exposures (t=0,1,2) | between (t=.5,1.5) | moving; *_ci = [low, high],
              95% bootstrap over source videos; n = images counted
  by_gap, by_gap_degraded   [{gap: "0.5-1 s", lo, hi, name, psnr, ssim, lpips, psnr_ci, n}]
  test_clips, test_videos
  ours_vs_best_baseline     {best_baseline, ours, clean|degraded: {S: {psnr, psnr_ci, baseline}}}  paired
              differences; each cell is against the baseline with the highest PSNR in that very cell.
              best_baseline is the best on clean input over all times (used for the strips)
  strips    {columns, note, items: [{file, kind, video, row, t, gap, moving_psnr_ours, moving_psnr_baseline}]}
              file is relative to the folder of metrics.json when possible
  config    {seed, bootstrap, limit, checkpoints: {name: step}, device}
"""
import argparse, hashlib, json, os, random, sys
from pathlib import Path
import cv2, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hs.baselines import BASELINES
from hs.degrade import damage
from hs.model import TriTime

TIMES = (0., .5, 1., 1.5, 2.)
SUBSETS = {"overall": (0, 1, 2, 3, 4), "exposures": (0, 2, 4), "between": (1, 3)}
GAPS = ((0, .5, "0.25-0.5 s"), (.5, 1, "0.5-1 s"), (1, 2, "1-2 s"), (2, 1e9, "over 2 s"))
CONDITIONS = ("clean", "degraded")
METRICS = ("psnr", "ssim", "lpips", "mpsnr", "mssim")


# ---------------------------------------------------------------- metrics (per image)
def psnr(a, b, mask=None):
    e = (a - b) ** 2
    if mask is None:
        mse = e.flatten(1).mean(1)
    else:
        n = mask.flatten(1).sum(1) * a.shape[1]
        mse = torch.where(n > 0, (e * mask).flatten(1).sum(1) / n.clamp(min=1), torch.full_like(n, float("nan")))
    return -10 * torch.log10(mse + 1e-10)


def ssim_map(a, b):
    """N,C,H-10,W-10 map of Wang et al. SSIM for images in 0..1."""
    c = a.shape[1]
    g = torch.exp(-(torch.arange(11, device=a.device, dtype=torch.float32) - 5) ** 2 / (2 * 1.5 ** 2))
    g = (g / g.sum()).view(1, 1, 1, 11).repeat(c, 1, 1, 1)
    blur = lambda z: F.conv2d(F.conv2d(z, g, groups=c), g.transpose(2, 3), groups=c)
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    c1, c2 = .01 ** 2, .03 ** 2
    return (2 * ma * mb + c1) * (2 * cov + c2) / ((ma * ma + mb * mb + c1) * (va + vb + c2))


def measure(out, y, mask, perceptual):
    """All five per-image metrics; `mask` (N,1,H,W) marks moving pixels."""
    m = ssim_map(out, y)
    small = mask[..., 5:-5, 5:-5]
    k = small.flatten(1).sum(1) * y.shape[1]
    enough = mask.flatten(1).sum(1) >= 64
    nan = torch.full_like(k, float("nan"))
    return dict(psnr=psnr(out, y), ssim=m.flatten(1).mean(1),
                lpips=perceptual(out.flip(1) * 2 - 1, y.flip(1) * 2 - 1).flatten(),   # BGR -> RGB
                mpsnr=torch.where(enough, psnr(out, y, mask), nan),
                mssim=torch.where(enough & (k > 0), (m * small).flatten(1).sum(1) / k.clamp(min=1), nan))


def mean_ci(values, video, draws):
    """Mean over images of a (clips, times) table and its 95% bootstrap interval over videos."""
    ok = np.isfinite(values)
    if not ok.any():
        return None, None, 0
    nv = draws.shape[1]
    s = np.bincount(video, np.where(ok, values, 0).sum(1), nv)
    n = np.bincount(video, ok.sum(1), nv)
    den = n[draws].sum(1)
    boot = s[draws].sum(1)[den > 0] / den[den > 0]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return round(float(s.sum() / n.sum()), 4), [round(float(lo), 4), round(float(hi), 4)], int(ok.sum())


def summarise(tab, video, draws):
    res = {}
    for name, cols in (*SUBSETS.items(), ("moving", SUBSETS["overall"])):
        keys = (("psnr", "mpsnr"), ("ssim", "mssim")) if name == "moving" else tuple((k, k) for k in ("psnr", "ssim", "lpips"))
        d = {}
        for out, src in keys:
            d[out], d[out + "_ci"], n = mean_ci(tab[src][:, cols], video, draws)
            d.setdefault("n", n)
        res[name] = d
    return res


# ---------------------------------------------------------------- data
def test_rows(data, limit):
    # keyed by clip: a video found in two source folders is listed twice by prepare.py but is one clip
    unique = {(r["file"], r["row"]): r for r in json.loads((data / "clips.json").read_text()) if r["test"]}
    rows = [unique[k] for k in sorted(unique)]
    random.Random(0).shuffle(rows)
    return rows[:limit] if limit else rows


def load_clip(data, row):
    """5,3,H,W uint8 in B,G,R order, cropped like the training-time evaluation."""
    c = np.load(data / "clips" / f"{row['file']}.npy", mmap_mode="r")[row["row"]]
    top = max(c.shape[1] - 320, 0) // 2
    c = c[:, top:top + 320, :448]
    return torch.from_numpy(np.ascontiguousarray(c[..., ::-1])).permute(0, 3, 1, 2)


def degrade(x, row, seed):
    """damage() on the CPU with a per-clip seed, so it does not depend on batch size, order or device."""
    key = f"{seed}/{row['file']}/{row['row']}".encode()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(hashlib.md5(key).hexdigest()[:12], 16))
        return damage(x[None])[0]


def batch(data, rows, seed, device):
    """Clips (N,5,3,H,W float) and the input for both conditions, per shape-compatible batch."""
    c = torch.stack([load_clip(data, r) for r in rows]).float() / 255
    x = torch.stack([c[:, 2 * i, i] for i in range(3)], 1)
    xd = torch.stack([degrade(a, r, seed) for a, r in zip(x, rows)])
    return c.to(device), dict(clean=x.to(device), degraded=xd.to(device))


# ---------------------------------------------------------------- methods
def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = TriTime()
    net.load_state_dict(ck["model"])
    return net.to(device).eval().requires_grad_(False), ck.get("step")


def model_method(net, device):
    amp = lambda: torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")

    def pad(x):
        h, w = x.shape[-2:]
        return F.pad(x, (0, -w % 32, 0, -h % 32), mode="replicate")

    def prepare(x):
        with amp():
            return net.features(pad(x))

    def run(x, t, feats):
        with amp():
            o = net(pad(x), torch.full((len(x),), t, device=x.device), feats)["rgb"]
        return o[..., :x.shape[-2], :x.shape[-1]]
    return prepare, run


def load_lpips(device):
    """LPIPS(alex). The package's own weight file is in the old pickle format, which recent torch
    refuses under weights_only=True; it is a trusted file, so lift that for this one load."""
    import lpips
    key = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    old = os.environ.get(key)
    os.environ[key] = "1"
    try:
        net = lpips.LPIPS(net="alex", verbose=False)
    finally:
        os.environ.pop(key) if old is None else os.environ.update({key: old})
    return net.to(device).eval().requires_grad_(False)


# ---------------------------------------------------------------- strips
def make_strips(a, data, rows, tables, methods, ours, best, device):
    """Up to nine largest wins and the three worst results of ours against the best baseline (moving pixels,
    one per video). The worst are picked first, so a video's win can never hide its failure."""
    d = tables[ours]["clean"]["mpsnr"] - tables[best]["clean"]["mpsnr"]
    weight = np.sqrt([r.get("moving", 1.) for r in rows])[:, None]
    score = np.where(np.isfinite(d), d * weight, np.nan)
    cand = [(score[i, j], i, j) for i in range(len(rows)) for j in range(5) if np.isfinite(score[i, j])]
    picks, used = [], set()
    for kind, order, want in (("hardest", sorted(cand), 3), ("gain", sorted((c for c in cand if c[0] > 0), reverse=True), 9)):
        for _, i, j in order:
            if want and rows[i]["file"] not in used:
                picks.append((kind, i, j)); used.add(rows[i]["file"]); want -= 1
    picks.sort(key=lambda p: p[0] != "gain")                 # shown gains first
    out = Path(a.strips) if a.strips else Path(a.out).parent / "strips"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("strip_*.webp"):
        old.unlink()
    items = []
    for k, (kind, i, j) in enumerate(picks):
        c, x = batch(data, [rows[i]], a.seed, device)
        x = x["clean"]
        panels = [x]
        for name in (best, ours):
            prepare, run = methods[name][1:]
            panels.append(run(x, TIMES[j], prepare(x)).float().clamp(0, 1))
        panels.append(c[:, j])
        im = [(p[0].permute(1, 2, 0).cpu().numpy() * 255 + .5).astype(np.uint8) for p in panels]   # BGR, as cv2 wants
        gap = np.full((len(im[0]), 6, 3), 255, np.uint8)
        path = out / f"strip_{k:02d}.webp"
        cv2.imwrite(str(path), np.hstack([v for p in im for v in (p, gap)][:-1]), [cv2.IMWRITE_WEBP_QUALITY, 92])
        items.append(dict(file=Path(os.path.relpath(path, Path(a.out).parent)).as_posix(), kind=kind,
                          video=rows[i]["file"], row=rows[i]["row"], t=TIMES[j], gap=rows[i]["gap"],
                          moving_psnr_ours=round(float(tables[ours]["clean"]["mpsnr"][i, j]), 2),
                          moving_psnr_baseline=round(float(tables[best]["clean"]["mpsnr"][i, j]), 2)))
    return dict(columns=["input ghost", methods[best][0], methods[ours][0], "truth"],
                note="Selected, not representative: 'gain' = largest advantage of ours over the best baseline on "
                     "moving pixels, weighted by amount of motion; 'hardest' = where ours does worst against it.",
                items=items)


# ---------------------------------------------------------------- main
@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ckpts", nargs="*", default=[], metavar="name=path")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--data", default="data")
    p.add_argument("--methods", nargs="*", default=list(BASELINES), choices=list(BASELINES))
    p.add_argument("--strips")
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--seed", type=int, default=1911)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    device, data = torch.device(a.device), Path(a.data)
    rows = test_rows(data, a.limit)
    if not rows:
        sys.exit(f"no rows with test=true in {data / 'clips.json'}")

    methods = {n: BASELINES[n] for n in a.methods}
    steps = {}
    for k, spec in enumerate(a.ckpts):
        name, sep, path = spec.partition("=")
        if not sep or name in methods or name in BASELINES:
            p.error(f"--ckpts wants unique name=path, got {spec}")
        net, steps[name] = load_model(path, device)
        methods[name] = ("TriTime (ours)" if k == 0 else {"noflow": "TriTime without the motion step"}.get(name, f"TriTime: {name}"), *model_method(net, device))
    if not methods:
        p.error("nothing to evaluate")

    perceptual = load_lpips(device)

    tables = {n: {c: {m: np.full((len(rows), 5), np.nan) for m in METRICS} for c in CONDITIONS} for n in methods}
    start = 0
    while start < len(rows):
        chunk = rows[start:start + a.bs]
        shapes = [load_clip(data, r).shape for r in chunk]
        chunk = chunk[:next((i for i, s in enumerate(shapes) if s != shapes[0]), len(chunk))]
        c, inputs = batch(data, chunk, a.seed, device)
        mask = ((c[:, 0] - c[:, 4]).abs().mean(1, keepdim=True) > 12 / 255 + 1e-6).float()
        for cond, x in inputs.items():
            for name, (_, prepare, run) in methods.items():
                state = prepare(x)
                for j, t in enumerate(TIMES):
                    out = run(x, t, state).float().clamp(0, 1)
                    for m, v in measure(out, c[:, j], mask, perceptual).items():
                        tables[name][cond][m][start:start + len(chunk), j] = v.cpu().numpy()
        start += len(chunk)
        print(f"{start}/{len(rows)} clips", flush=True)

    videos = sorted({r["file"] for r in rows})
    video = np.array([videos.index(r["file"]) for r in rows])
    draws = np.random.default_rng(a.seed).integers(0, len(videos), (a.boot, len(videos)))
    res = dict(rows=[], by_gap=[], by_gap_degraded=[], test_clips=len(rows), test_videos=len(videos))
    for name, (label, *_) in methods.items():
        s = {c: summarise(tables[name][c], video, draws) for c in CONDITIONS}
        o = s["clean"]["overall"]
        res["rows"].append(dict(name=name, label=label, kind="model" if name in steps else "baseline",
                                psnr=o["psnr"], ssim=o["ssim"], lpips=o["lpips"], **s))
        for cond, key in zip(CONDITIONS, ("by_gap", "by_gap_degraded")):
            for lo, hi, gap in GAPS:
                sel = np.array([lo <= r["gap"] < hi for r in rows])
                if not sel.any():
                    continue
                e = dict(gap=gap, lo=lo, hi=hi if hi < 1e9 else None, name=name)
                for m in ("psnr", "ssim", "lpips"):
                    # videos without a clip in this bucket carry zero weight in the bootstrap
                    e[m], ci, n = mean_ci(np.where(sel[:, None], tables[name][cond][m], np.nan), video, draws)
                    if m == "psnr":
                        e["psnr_ci"], e["n"] = ci, n
                res[key].append(e)

    base = [r for r in res["rows"] if r["kind"] == "baseline"]
    if steps and base:
        ours, best = next(iter(steps)), max(base, key=lambda r: r["psnr"])["name"]
        diff = {}
        for cond in CONDITIONS:
            diff[cond] = {}
            for sub, cols in (*SUBSETS.items(), ("moving", SUBSETS["overall"])):
                m = "mpsnr" if sub == "moving" else "psnr"
                rival = max(base, key=lambda r: -np.inf if r[cond][sub]["psnr"] is None else r[cond][sub]["psnr"])["name"]
                v, ci, _ = mean_ci((tables[ours][cond][m] - tables[rival][cond][m])[:, cols], video, draws)
                diff[cond][sub] = dict(psnr=v, psnr_ci=ci, baseline=rival)
        res["ours_vs_best_baseline"] = dict(ours=ours, best_baseline=best, **diff)
        res["strips"] = make_strips(a, data, rows, tables, methods, ours, best, device)
    res["config"] = dict(seed=a.seed, bootstrap=a.boot, limit=a.limit, checkpoints=steps, device=device.type)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, allow_nan=False))
    for r in res["rows"]:
        print(f"{r['name']:12s} clean psnr {r['psnr']:.2f} ssim {r['ssim']:.4f} lpips {r['lpips']:.4f}"
              f" | degraded psnr {r['degraded']['overall']['psnr']:.2f}")
    return res


if __name__ == "__main__":
    main()
