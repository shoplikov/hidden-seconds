"""Fetch, split and register Prokudin-Gorskii triple-exposure plates.

A plate holds three exposures stacked top to bottom: blue, green, red.
The Library of Congress gives the exposure order as blue -> green -> red, so
index 0, 1, 2 is both the filter and the moment in time.
"""
from __future__ import annotations
import time, urllib.request
from pathlib import Path
import cv2
import numpy as np

BASE = "https://tile.loc.gov/storage-services"
UA = {"User-Agent": "hidden-seconds/0.1 (academic, non-commercial)"}


def url(n: int, full: bool = False) -> str:
    folder = f"{n // 100 * 100:05d}"
    if full:
        return f"{BASE}/master/pnp/prok/{folder}/{n:05d}u.tif"
    return f"{BASE}/service/pnp/prok/{folder}/{n:05d}v.jpg"


def fetch(n: int, out: Path, full: bool = False, tries: int = 4) -> Path | None:
    """Download one scan. A size check rejects cut-off files."""
    p = Path(out) / f"{n:05d}{'.tif' if full else '.jpg'}"
    if p.exists():
        return p
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url(n, full), headers=UA), timeout=60) as r:
                data = r.read()
                want = int(r.headers.get("content-length") or len(data))
            if len(data) == want:
                p.write_bytes(data)
                return p
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except Exception:
            pass
        time.sleep(2 ** k)
    return None


def split(gray: np.ndarray) -> list[np.ndarray]:
    h = gray.shape[0] // 3
    x = gray.astype(np.float32) / (65535.0 if gray.dtype == np.uint16 else 255.0)
    return [x[i * h:(i + 1) * h] for i in range(3)]


def structure(x: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Locally normalised gradient magnitude: comparable across colour filters."""
    x = cv2.GaussianBlur(x, (0, 0), sigma)
    g = cv2.magnitude(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1))
    return g / (cv2.GaussianBlur(g, (0, 0), 12 * sigma) + 0.02)


def _affine(ref: np.ndarray, mov: np.ndarray) -> np.ndarray:
    a = int(min(ref.shape) * 0.12)
    mask = np.zeros(ref.shape, np.uint8)
    mask[a:-a, a:-a] = 1
    r, v = structure(ref), structure(mov)
    win = cv2.createHanningWindow((r.shape[1] - 2 * a, r.shape[0] - 2 * a), cv2.CV_32F)
    M = np.eye(2, 3, dtype=np.float32)
    M[:, 2] = cv2.phaseCorrelate(r[a:-a, a:-a], v[a:-a, a:-a], win)[0]
    try:
        _, M = cv2.findTransformECC(r, v, M, cv2.MOTION_AFFINE, (3, 100, 1e-5), mask, 5)
    except cv2.error:
        pass
    return M


def register(chs: list[np.ndarray], work: int = 400) -> list[np.ndarray]:
    """Register blue and red onto green with a coarse-to-fine affine (static scene only)."""
    ref = chs[1]
    out = [None, ref, None]
    s = min(1.0, work / ref.shape[0])
    small = [cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for c in chs]
    for i in (0, 2):
        M = _affine(small[1], small[i])
        M[:, 2] /= s
        for level in (1600,):  # refine on a larger copy when the scan is big
            f = level / ref.shape[0]
            if f < 1 and f > s * 1.5:
                a, b = (cv2.resize(c, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) for c in (ref, chs[i]))
                m = M.copy(); m[:, 2] *= f
                k = int(min(a.shape) * 0.12)
                mask = np.zeros(a.shape, np.uint8); mask[k:-k, k:-k] = 1
                try:
                    _, m = cv2.findTransformECC(structure(a, 1.5), structure(b, 1.5), m.astype(np.float32),
                                                cv2.MOTION_AFFINE, (3, 40, 1e-5), mask, 5)
                    m[:, 2] /= f
                    M = m
                except cv2.error:
                    pass
        out[i] = cv2.warpAffine(chs[i], M, ref.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REPLICATE)
    return out
