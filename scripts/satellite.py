"""Measure aircraft speed from the colour ghosts in Sentinel-2 images, and check it against public ADS-B records.

Sentinel-2 records blue, green and red at slightly different times (0, 0.527, 1.005 s, ESA MSI guide). A moving plane is
therefore printed three times, in three colours. Neighbouring detector strips see the bands in opposite order.

  python scripts/satellite.py adsb  2026-08-14 adsb.tar        keep the aircraft over Europe around the overpass
  python scripts/satellite.py scene S2C_32UMA_20260814_0_L2A   find planes, write out/<scene>.json and .npz crops
  python scripts/satellite.py match                            join both, write out/satellite.json
  python scripts/satellite.py report                           print the accuracy
"""
import json, os, sys, gzip, tarfile, time, urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
T = (0., .527, 1.005)          # seconds after blue
CRUISE = 11000.                # metres, used when the altitude is not known
W = Path(os.environ.get("SAT", "sat")); BOX = (-5, 44, 17, 55); HALF = 64
S3 = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/"


def adsb(day, tar):
    """Stream a day of adsb.lol traces; keep position reports over BOX between 10:00 and 12:00 UTC."""
    import calendar
    t0 = calendar.timegm(time.strptime(day, "%Y-%m-%d")) + 36000; out = []
    with tarfile.open(fileobj=sys.stdin.buffer if tar == "-" else open(tar, "rb"), mode="r|") as f:
        for m in f:
            if "trace_full_" not in m.name: continue
            b = f.extractfile(m).read()
            try: d = json.loads(gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b)
            except Exception: continue
            k = []
            for p in d.get("trace", []):
                t = d["timestamp"] + p[0]
                if not (t0 <= t <= t0 + 7200 and BOX[0] < p[2] < BOX[2] and BOX[1] < p[1] < BOX[3]): continue
                alt = p[10] if len(p) > 10 and p[10] is not None else p[3]
                if isinstance(alt, (int, float)) and p[4] and p[5] is not None: k.append([t, p[1], p[2], alt * .3048, p[4] * .514444, p[5]])
            if len(k) > 1: out.append(dict(type=d.get("t", ""), name=d.get("desc", ""), p=k))
    (W / "adsb").mkdir(parents=True, exist_ok=True); (W / "adsb" / f"{day}.json").write_text(json.dumps(out)); print(day, len(out), "aircraft")


def angles(root):
    """(detector, band) -> tan(view angle) towards the satellite as east, north on the 5 km grid."""
    D = {}
    for g in root.iter("Viewing_Incidence_Angles_Grids"):
        if g.get("bandId") in ("1", "2", "3"):
            f = lambda n: np.array([list(map(float, v.text.split())) for v in g.find(n + "/Values_List")])
            z, a = np.tan(np.radians(f("Zenith"))), np.radians(f("Azimuth"))
            D[int(g.get("detectorId")), int(g.get("bandId")) - 1] = np.stack([z * np.sin(a), z * np.cos(a)])
    return D


def centre(r, y, x, k=3):
    w = np.clip(r[y-k:y+k+1, x-k:x+k+1], 0, None); w = np.where(w > .25 * w.max(), w, 0); g = np.arange(-k, k + 1)
    return y + (w.sum(1) * g).sum() / w.sum(), x + (w.sum(0) * g).sum() / w.sum()


def find(a, N=2196, pad=50):
    """Bright spots that exist in one colour only, in groups of three: evenly spaced along a line, blue-green-red."""
    import cv2
    from scipy.ndimage import maximum_filter
    from scipy.spatial import cKDTree
    H = a.shape[1]; out = []
    for y0 in range(0, H, N):
        for x0 in range(0, H, N):
            ya, xa = max(0, y0 - pad), max(0, x0 - pad)
            c = a[:, ya:y0+N+pad, xa:x0+N+pad].astype(np.float32)
            if (c == 0).mean() > .3: continue
            h = np.stack([x - cv2.blur(x, (41, 41)) for x in c]); P = []; R = []
            for k in range(3):
                r = cv2.GaussianBlur(h[k] - np.maximum(h[(k+1) % 3], h[(k+2) % 3]), (0, 0), .9); r -= np.median(r)
                z = r / (1.48 * np.median(np.abs(r)) + 15); m = (z == maximum_filter(z, 7)) & (z > 7)
                m[:5] = m[-5:] = 0; m[:, :5] = m[:, -5:] = 0
                yy, xx = np.nonzero(m); P.append((np.c_[yy, xx].reshape(-1, 2), z[yy, xx])); R.append(r)
            if min(len(p[0]) for p in P) == 0 or max(len(p[0]) for p in P) > 6000: continue
            tg, tr = cKDTree(P[1][0]), cKDTree(P[2][0])
            for n, b in enumerate(P[0][0]):
                for j in tr.query_ball_point(b, 42):
                    d = P[2][0][j] - b
                    if np.hypot(*d) < 8: continue
                    q, i = tg.query(b + d * T[1] / T[2])
                    if q > 1.6: continue
                    pts = [centre(R[k], *P[k][0][s]) for k, s in enumerate((n, i, j))]
                    out.append((float(min(P[0][1][n], P[1][1][i], P[2][1][j])), [(y + ya, x + xa) for y, x in pts]))
    out.sort(key=lambda o: -o[0]); keep = []
    for o in out:
        if all(np.hypot(o[1][1][0] - k[1][1][0], o[1][1][1] - k[1][1][1]) > 40 for k in keep): keep.append(o)
    return keep


def scene(i):
    import rasterio
    from pyproj import Transformer, Proj
    os.environ.update(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_TIMEOUT="60")
    _, t, d, *_ = i.split("_"); b = f"{S3}{int(t[:2])}/{t[2]}/{t[3:]}/{d[:4]}/{int(d[4:6])}/{i}/"
    def band(k):
        with rasterio.open("/vsicurl/" + b + k + ".tif") as r: return r.read(1), r.transform, r.crs.to_epsg()
    with ThreadPoolExecutor(3) as p: r = list(p.map(band, ("B02", "B03", "B04")))
    a = np.stack([x[0] for x in r]); tf, epsg = r[0][1:]
    root = ET.fromstring(urllib.request.urlopen(b + "granule_metadata.xml", timeout=60).read()); D = angles(root)
    sense = next(x.text for x in root.iter() if x.tag.endswith("SENSING_TIME")); ll = Transformer.from_crs(epsg, 4326, always_xy=True); pr = Proj(epsg)
    found, crops = [], []
    for s, p in find(a):
        p = np.array(p); y, x = p[1]; gy, gx = int(y * 10 / 5000), int(x * 10 / 5000); views = []
        for n in sorted({k[0] for k in D}):
            v = [D[n, k][:, gy, gx] for k in range(3)]
            if not np.isnan(v).any():
                # the satellite flies south over Europe: if red is seen from further south than blue, blue came first
                views.append(dict(detector=n, order=1 if (v[2] - v[0])[1] < 0 else -1, shift=(v[2] - v[0]).tolist(), view=v[1].tolist()))
        if not views: continue
        E, N = tf * (x + .5, y + .5); lon, lat = ll.transform(E, N); c = [int(np.clip(round(v), HALF, a.shape[1] - HALF)) for v in (y, x)]
        found.append(dict(score=round(s, 1), lat=lat, lon=lon, px=p.round(2).tolist(), corner=[c[0] - HALF, c[1] - HALF], row=float(y), views=views,
                          turn=float(pr.get_factors(lon, lat).meridian_convergence), d=[float(p[2, 1] - p[0, 1]) * 10, float(p[0, 0] - p[2, 0]) * 10]))
        crops.append(a[:, c[0]-HALF:c[0]+HALF, c[1]-HALF:c[1]+HALF])
    (W / "out").mkdir(parents=True, exist_ok=True)
    (W / "out" / f"{i}.json").write_text(json.dumps(dict(scene=i, time=sense, planes=found))); np.savez_compressed(W / "out" / f"{i}.npz", crops=np.array(crops))
    print(i, sense, len(found), flush=True)


def velocity(f, view, h):
    """East, north m/s. The apparent shift mixes the plane's motion with parallax; the height h separates them."""
    v = (np.array(f["d"]) + h * np.array(view["shift"])) / (view["order"] * T[2])
    g = np.radians(f["turn"]); return np.array([v[0] * np.cos(g) + v[1] * np.sin(g), -v[0] * np.sin(g) + v[1] * np.cos(g)])


def match(far=500., margin=12.):
    """Nearest aircraft in the flight records by position only. Speed and heading are never used to choose the match.
    Where two detector strips overlap the order of the colours is unclear, so those planes get no speed (clear = false)."""
    import calendar
    A, rows, total = {}, [], 0
    for j in sorted((W / "out").glob("S2*.json")):
        s = json.loads(j.read_text()); day = s["time"][:10]
        if day not in A: A[day] = [dict(c, p=np.array(c["p"])) for c in json.loads((W / "adsb" / f"{day}.json").read_text())]
        t0 = calendar.timegm(time.strptime(s["time"][:19], "%Y-%m-%dT%H:%M:%S"))
        near_t = []      # aircraft in the air at that moment, with the record around it
        for c in A[day]:
            p = c["p"]
            if p[0, 0] - 5 <= t0 <= p[-1, 0] + 5:
                k = np.searchsorted(p[:, 0], t0).clip(1, len(p) - 1)
                if p[k, 0] - p[k-1, 0] <= 90: near_t.append((p[k, 1], p[k, 2], c, p[max(0, k-40):k+40]))
        for n, f in enumerate(s["planes"]):
            total += 1; best = []; kx = 111320 * np.cos(np.radians(f["lat"]))
            if any(r["day"] == day and np.hypot((r["lat"] - f["lat"]) * 111320, (r["lon"] - f["lon"]) * kx) < 400 for r in rows): total -= 1; continue
            for la0, lo0, c, p in near_t:
                if abs(la0 - f["lat"]) > .2 or abs(lo0 - f["lon"]) > .35: continue
                for t in np.arange(t0 - margin, t0 + margin + .1, .5):
                    la, lo, al, gs = (np.interp(t, p[:, 0], p[:, q]) for q in (1, 2, 3, 4)); near = p[np.abs(p[:, 0] - t).argmin()]
                    u = np.array(f["views"][0]["view"]) * al      # the plane is drawn away from the satellite by h * tan(angle)
                    e = np.hypot((la - f["lat"]) * 111320 - u[1], (lo - f["lon"]) * kx - u[0])
                    best.append((e, t - t0, al, gs, near[5], id(c), c["type"], c["name"]))
            best.sort(key=lambda b: b[0]); hit = best[0] if best and best[0][0] < far else None
            rows.append(dict(day=day, scene=s["scene"], n=n, lat=f["lat"], lon=f["lon"], score=f["score"], views=f["views"], clear=len(f["views"]) == 1, d=f["d"], turn=f["turn"], px=f["px"], corner=f["corner"],
                             raw=np.hypot(*velocity(f, f["views"][0], 0)), cruise=np.hypot(*velocity(f, f["views"][0], CRUISE)),
                             hit=None if hit is None else dict(miss=hit[0], dt=hit[1], alt=hit[2], speed=hit[3], track=hit[4], type=hit[6], name=hit[7])))
            if hit and rows[-1]["clear"]:
                v = velocity(f, f["views"][0], hit[2]); rows[-1].update(speed=np.hypot(*v), heading=np.degrees(np.arctan2(v[0], v[1])) % 360)
    (W / "out" / "satellite.json").write_text(json.dumps(rows, indent=1, default=float)); return rows


def report(rows):
    """Errors in m/s over planes with a flight record and a clear colour order. Nothing is dropped as an outlier."""
    ok = [r for r in rows if r["hit"] and r["clear"]]; true = np.array([r["hit"]["speed"] for r in ok]); turn = np.array([(r["heading"] - r["hit"]["track"] + 180) % 360 - 180 for r in ok])
    print(f"found {len(rows)} | with a record {sum(r['hit'] is not None for r in rows)} | strips overlap {sum(r['hit'] is not None and not r['clear'] for r in rows)} | compared {len(ok)}")
    for k, n in (("speed", "height from the record"), ("cruise", "height guessed, 11 km"), ("raw", "no height correction")):
        e = np.array([r[k] for r in ok]) - true; a = np.abs(e)
        print(f"{n:24s} median |error| {np.median(a):5.1f} m/s = {np.median(a / true) * 100:4.1f}% | 90% below {np.percentile(a, 90):5.1f} | bias {np.median(e):+5.1f} | r {np.corrcoef(true, true + e)[0, 1]:.3f}")
    print(f"direction median |error| {np.median(np.abs(turn)):.1f} deg, 90% below {np.percentile(np.abs(turn), 90):.1f}; position median miss {np.median([r['hit']['miss'] for r in ok]):.0f} m")


if __name__ == "__main__":
    c, *a = sys.argv[1:]
    if c == "adsb": adsb(*a)
    elif c == "scene": [scene(i) for i in a]
    elif c == "match":
        for r in match():
            h = r["hit"]; print(r["scene"], f"z{r['score']:.0f} det{[(v['detector'], v['order']) for v in r['views']]} raw {r['raw']:.0f} cruise {r['cruise']:.0f}", "| no record" if h is None else "| strips overlap" if not r["clear"] else
                                f"| measured {r['speed']:.0f} m/s {r['heading']:.0f}° | record {h['speed']:.0f} m/s {h['track']:.0f}° alt {h['alt']:.0f} miss {h['miss']:.0f} m dt {h['dt']:+.1f} {h['type']}")
    elif c == "report": report(json.loads((W / "out" / "satellite.json").read_text()))
