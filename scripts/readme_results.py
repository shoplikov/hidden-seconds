"""Fill the results block of README.md from web/data/metrics.json, so no number is typed by hand."""
import json, re
from pathlib import Path
m = json.load(open("web/data/metrics.json")); f = lambda v, k: f"{v[k]:.2f}" if "psnr" in k else f"{v[k]:.3f}"
L = [f"Measured on {m['test_clips']} clips from {m['test_videos']} videos that were not used in training. PSNR and SSIM: higher is better. LPIPS: lower is better.", "",
     "| Method | PSNR | SSIM | LPIPS | PSNR, moving parts | PSNR, damaged input |", "|---|---|---|---|---|---|"]
for r in m["rows"]:
    c, b = r["clean"], "**" if r["name"] == "ours" else ""
    L.append("| " + " | ".join(b + x + b for x in (r["label"], f(c["overall"], "psnr"), f(c["overall"], "ssim"), f(c["overall"], "lpips"), f(c["moving"], "psnr"), f(r["degraded"]["overall"], "psnr"))) + " |")
p = Path("README.md"); s = p.read_text()
p.write_text(re.sub(r"(<!-- results -->).*?(<!-- /results -->)", lambda k: k[1] + "\n" + "\n".join(L) + "\n" + k[2], s, flags=re.S))
