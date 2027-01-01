"""Results of satellite.py and satellite_net.py -> web/data/satellite.json.   python scripts/satellite_site.py <folder with satellite.json, satellite_net.json>"""
import json, sys
from pathlib import Path
import numpy as np
SHOW = {  # picked by hand for the page; the last one is a failure, on purpose
    "S2C_30UYE_20260525_0_L2A:0": ("Airbus A350", "North Sea"), "S2C_33UVP_20260812_0_L2A:0": ("Airbus A380", "Upper Austria"),
    "S2C_30TVT_20260525_0_L2A:0": ("Boeing 777", "Off Brittany, France"), "S2C_33TVL_20260812_0_L2A:0": ("Boeing 787", "Western Slovenia"),
    "S2C_30UYD_20260525_0_L2A:0": ("Airbus A320", "Off Norfolk, England"), "S2B_32UNV_20260525_0_L2A:0": ("Airbus A380", "Southern Germany"),
    "S2A_32UMA_20260525_1_L2A:0": ("Boeing 787", "Frankfurt, Germany"), "S2C_30UXA_20260813_0_L2A:2": ("Airbus A320", "English Channel")}
if __name__ == "__main__":
    d = Path(sys.argv[1]); R = json.loads((d / "satellite.json").read_text()); net = json.loads((d / "satellite_net.json").read_text())
    ok = [r for r in R if r["hit"] and r["clear"]]; by = {f"{r['scene']}:{r['n']}": r for r in R}; show = []
    for k, (name, where) in SHOW.items():
        r = by[k]; h = r["hit"]; day = r["day"]
        show.append(dict(key=k.replace(":", "-"), type=name, where=where, date=f"{int(day[8:])} {['May', 'June', 'July', 'August'][int(day[5:7]) - 5]} {day[:4]}", order=r["views"][0]["order"],
                         gap=round(float(np.hypot(*r["d"]))), speed=round(r["speed"], 1), record=round(h["speed"], 1), heading=round(r["heading"]), track=round(h["track"]), alt=round(h["alt"]),
                         at=[[round((p[1] - r["corner"][1] + .5) / 128, 4), round((p[0] - r["corner"][0] + .5) / 128, 4)] for p in r["px"]], bad=abs(r["speed"] / h["speed"] - 1) > .1))
    s, t = np.array([r["speed"] for r in ok]), np.array([r["hit"]["speed"] for r in ok]); e = np.abs(s / t - 1); w = np.array([abs((r["heading"] - r["hit"]["track"] + 180) % 360 - 180) for r in ok]); c = np.array([r["cruise"] for r in ok])
    L, B = np.median([n["left"] for n in net]), np.median([n["back"] for n in net]); days = {r["day"] for r in R}
    out = dict(sum=dict(scenes=108, all=109, days={3: "three"}[len(days)], planes=len(ok), median=f"{np.median(e) * 100:.1f}%", within10=f"{np.mean(e < .1) * 100:.0f}%", turn=f"{np.median(w):.1f}°", found=len(R), none=sum(r["hit"] is None for r in R),
               overlap=sum(bool(r["hit"]) and not r["clear"] for r in R), cruise=f"{np.median(np.abs(c / t - 1)) * 100:.1f}%", gone=f"{(1 - L) * 100:.0f}%", back=f"{B * 100:.0f}%", nets=len(net)),
               show=show, points=[[round(r["speed"], 1), round(r["hit"]["speed"], 1), r["hit"]["type"]] for r in ok])
    Path("web/data/satellite.json").write_text(json.dumps(out, ensure_ascii=False)); print(json.dumps(out["sum"], ensure_ascii=False, indent=0))
