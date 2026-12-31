"""Drop test clips that look like a near-copy of any training or validation clip (same shoot under another file name).
Writes data/final/clips.json for scripts/evaluate.py --data data/final. Run once, after preparation is done."""
import json
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np


def signs(rows):
    """Two small signatures of one video: colour layout of its first and last clip."""
    c = np.load(f"data/clips2/{rows[0]['file']}.npy", mmap_mode="r"); out = []
    for i in {0, len(c) - 1}:
        v = cv2.resize(np.asarray(c[i, 2]), (14, 10), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        out.append((v - v.mean()) / (np.linalg.norm(v - v.mean()) + 1e-6))
    return rows[0]["video"], rows[0]["split"], np.stack(out)


if __name__ == "__main__":
    idx = json.load(open("data/clips2.json")); by = {}
    for r in idx: by.setdefault(r["video"], []).append(r)
    with Pool(6) as p: S = p.map(signs, by.values(), chunksize=32)
    tr = np.concatenate([s for _, k, s in S if k != "test"]); bad = {}
    seen = []
    for v, k, s in S:
        if k != "test": continue
        m = float((s @ tr.T).max()); twin = max([float((s @ q.T).max()) for q in seen], default=0)
        if m > .97 or twin > .97: bad[v] = round(max(m, twin), 3)
        else: seen.append(s)
    keep = [r for r in idx if r["split"] == "test" and r["video"] not in bad]
    out = Path("data/final"); out.mkdir(exist_ok=True); link = out / "clips"
    if not link.exists(): link.symlink_to(Path("data/clips2").resolve())
    (out / "clips.json").write_text(json.dumps(keep))
    print("SPLIT test videos kept", len(seen), "dropped as near-copies", len(bad), "clips", len(keep), "train videos", sum(k == "train" for _, k, _ in S))
