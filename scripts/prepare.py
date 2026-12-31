"""Modern videos -> training clips of five RGB moments (t = 0, .5, 1, 1.5, 2 exposure gaps).

Only tripod-like shots are kept: on the real plates the camera barely moves, the scene does.
Every moment is an average over a short window, imitating exposures that lasted a while.
"""
import glob, hashlib, json, random, sys
from multiprocessing import Pool
from pathlib import Path
import av, cv2, numpy as np
H, W = 320, 448
OUT = Path("data/clips2"); OUT.mkdir(parents=True, exist_ok=True)


def sources():
    return sorted(glob.glob("data/pexels/*.mp4") + glob.glob("data/videos/*.mp4"))


def decode(path, limit=12):
    c = av.open(path); s = c.streams.video[0]
    fps = float(s.average_rate or 25); step = max(1, round(fps / 12)); out = []
    for k, fr in enumerate(c.decode(s)):
        if k / fps > limit: break
        if k % step: continue
        sc = max(H / fr.height, W / fr.width) * 1.12
        out.append(fr.to_ndarray(format="rgb24", width=int(fr.width * sc) // 2 * 2, height=int(fr.height * sc) // 2 * 2))
    return out, fps / step


def camera_shift(a, b):
    a, b = (cv2.resize(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) for x in (a, b))
    p = cv2.goodFeaturesToTrack(a, 300, .01, 8)
    if p is None or len(p) < 20: return 99.
    q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None)
    d = np.linalg.norm((q - p)[st.ravel() == 1].reshape(-1, 2), axis=1) * 2
    return float(np.percentile(d, 30)) if len(d) > 15 else 99.  # the stillest third is background


def handheld(path):
    """Cheap first look: compare keyframes only, and drop videos whose camera clearly moves."""
    c = av.open(path); s = c.streams.video[0]; s.codec_context.skip_frame = "NONKEY"; fr = []
    for f in c.decode(s):
        fr.append((f.time or 0, f.to_ndarray(format="rgb24", width=W, height=W * f.height // f.width // 2 * 2)))
        if len(fr) == 5 or fr[-1][0] > 12: break
    sh = [camera_shift(a[1], b[1]) for a, b in zip(fr, fr[1:]) if b[0] - a[0] > .3]
    return bool(sh) and min(sh) > 2.5


def work(path):
    """Write this video's clips once; a finished video leaves a .json, so reruns resume."""
    vid = Path(path).stem; done = OUT / f"{vid}.json"
    if done.exists(): return json.loads(done.read_text())
    cv2.setNumThreads(1); res = []; rng = random.Random(vid)
    bucket = int(hashlib.md5(vid.encode()).hexdigest(), 16) % 20
    split = {0: "test", 1: "val"}.get(bucket, "train"); test = split == "test"
    try: fr, fps = ([], 1) if handheld(path) else decode(path)
    except Exception: fr, fps = [], 1
    if fr:
        kept = 0
        for _ in range(12):
            if kept >= (6 if split == "train" else 2): break
            g2 = max(1, round(2 ** rng.uniform(-2, 1.8) * fps / 2))   # whole frames, so t = .5 and 1.5 are exact
            gap = 2 * g2 / fps                               # about 0.2 to 3.5 s between exposures
            exp = rng.choice([0, rng.uniform(0, .7)]) * gap  # exposure length
            n = max(1, round(exp * fps)); span = 4 * g2 + n
            if span >= len(fr): continue
            s = rng.randrange(len(fr) - span)
            idx = [s + j * g2 for j in range(5)]
            if camera_shift(fr[idx[0]], fr[idx[4]]) > .7: continue
            y, x = rng.randrange(fr[0].shape[0] - H + 1), rng.randrange(fr[0].shape[1] - W + 1)
            clip = np.stack([np.mean([fr[i + k][y:y + H, x:x + W] for k in range(n)], 0) for i in idx]).round().astype(np.uint8)
            d = np.abs(clip[0].astype(int) - clip[4]).mean(2)
            mov = float((d > 12).mean())
            if not .015 < mov < .75: continue
            res.append((clip, dict(video=vid, gap=round(gap, 3), exposure=round(exp, 3), moving=round(mov, 3), split=split, test=test))); kept += 1
    if res: np.save(OUT / f"{vid}.npy", np.stack([r[0] for r in res]))
    meta = [dict(file=vid, row=i, **r[1]) for i, r in enumerate(res)]
    done.write_text(json.dumps(meta)); return meta


if __name__ == "__main__":
    jobs = sources(); random.Random(0).shuffle(jobs)
    idx = []
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 7, maxtasksperchild=50) as p:
        for k, r in enumerate(p.imap_unordered(work, jobs, chunksize=2)):
            idx += r
            if k % 50 == 0: print(k, len(jobs), len(idx), flush=True); json.dump(idx, open("data/clips2.json", "w"))
    json.dump(idx, open("data/clips2.json", "w"))
    print("DONE", len(idx), {k: sum(i["split"] == k for i in idx) for k in ("train", "val", "test")}, "videos", len({i["video"] for i in idx}))
