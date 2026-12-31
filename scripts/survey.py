"""Scan every plate and rank it by coherent motion between the three exposures."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parents[1]))
from hs.plates import fetch, split, register, structure
D = Path("data/plates_small"); D.mkdir(parents=True, exist_ok=True)


def flow(a, b):
    f = lambda x: np.clip(structure(x) * 60, 0, 255).astype(np.uint8)
    d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return d.calc(f(a), f(b), None)


def score(p):
    cv2.setNumThreads(1)
    try:
        b, g, r = register(split(cv2.imread(str(p), 0)))
        k = 26
        f1, f2 = flow(b, g)[k:-k, k:-k], flow(g, r)[k:-k, k:-k]
        tex = structure(g)[k:-k, k:-k] > 0.8
        m1, m2 = np.linalg.norm(f1, axis=2), np.linalg.norm(f2, axis=2)
        # real motion continues in the same direction over both gaps; matching noise does not
        cos = (f1 * f2).sum(2) / (m1 * m2 + 1e-3)
        mv = tex & (m1 > .8) & (m2 > .8) & (cos > .7) & (np.maximum(m1, m2) < 25)
        still = float((tex & (m1 < .5) & (m2 < .5)).sum() / max(tex.sum(), 1))
        return dict(id=int(p.stem), moving=float(mv.sum() / max(tex.sum(), 1)), still=still,
                    speed=float(np.median((m1 + m2)[mv]) / 2) if mv.any() else 0.0)
    except Exception as e:
        return dict(id=int(p.stem), error=str(e)[:80])


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as ex:
        ps = [p for p in ex.map(lambda n: fetch(n, D), range(1, 1911)) if p]
    print("downloaded", len(ps), flush=True)
    with Pool(7) as pool:
        out = pool.map(score, ps, chunksize=8)
    json.dump(out, open("data/survey.json", "w"))
    ok = [o for o in out if "error" not in o]
    print("DONE scored", len(ok), "errors", len(out) - len(ok))
