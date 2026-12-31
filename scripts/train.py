import argparse, json, math, random, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, lpips
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, str(Path(__file__).parents[1]))
from hs.model import TriTime, warp
from hs.degrade import tone, damage, passers_by, vivid


def index():
    """The clip list grows while preparation is still running, so retry if it is mid-write."""
    for _ in range(20):
        try: return json.load(open("data/clips2.json"))
        except ValueError: time.sleep(1)
    raise RuntimeError("clips2.json is unreadable")


class Clips(Dataset):
    def __init__(s, split, size=256):
        s.rows = [r for r in index() if r["split"] == split]; s.size, s.test = size, split != "train"
    def __len__(s): return len(s.rows)
    def __getitem__(s, i):
        r = s.rows[i]; c = np.load(f"data/clips2/{r['file']}.npy", mmap_mode="r")[r["row"]]
        z = s.size; H, W = c.shape[1:3]
        if s.test: c = c[:, (H - 320) // 2:, :448]
        else:
            y, x = random.randrange(H - z + 1), random.randrange(W - z + 1); c = c[:, y:y + z, x:x + z]
            if random.random() < .5: c = c[:, :, ::-1]
            if random.random() < .5: c = c[::-1]
        return torch.from_numpy(np.ascontiguousarray(c[..., ::-1])).permute(0, 3, 1, 2)  # to B,G,R


def psnr(a, b): return -10 * torch.log10(((a - b) ** 2).flatten(1).mean(1) + 1e-8)


@torch.no_grad()
def evaluate(net, dl):
    net.eval(); P, B = [], []
    for c in dl:
        c = c.cuda().float() / 255; x = torch.stack([c[:, 2 * i, i] for i in range(3)], 1)
        for j in range(5):
            t = torch.full((len(c),), j / 2, device="cuda")
            with torch.autocast("cuda", torch.bfloat16): o = net(x, t)["rgb"]
            P.append(psnr(o.clamp(0, 1), c[:, j])); B.append(psnr(x, c[:, j]))
    net.train(); return torch.cat(P).mean().item(), torch.cat(B).mean().item()


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--name", default="main"); a.add_argument("--steps", type=int, default=60000)
    a.add_argument("--bs", type=int, default=16); a.add_argument("--lr", type=float, default=3e-4); a.add_argument("--noflow", action="store_true")
    a = a.parse_args(); out = Path("runs") / a.name; out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True; torch.set_float32_matmul_precision("high")
    net = TriTime().cuda(); ema = TriTime().cuda(); ema.load_state_dict(net.state_dict())
    if a.noflow:
        for u in net.up: u.requires_grad_(False)
    print("params M", sum(p.numel() for p in net.parameters()) / 1e6, flush=True)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], a.lr, weight_decay=1e-4)
    perc = lpips.LPIPS(net="vgg", verbose=False).cuda().requires_grad_(False)
    step, t0, log = 0, time.time(), {}
    while step < a.steps:
        tr = DataLoader(Clips("train"), a.bs, True, num_workers=6, drop_last=True, pin_memory=True, prefetch_factor=4)   # rebuilt each epoch: new clips join
        print("epoch clips", len(tr.dataset), flush=True)
        for c in tr:
            for g in opt.param_groups:
                g["lr"] = a.lr * min(1, step / 1000) * (.02 + .98 * .5 * (1 + math.cos(math.pi * min(1, step / a.steps))))
            c, part = passers_by(vivid(c.cuda(non_blocking=True).float() / 255)); c = tone(c); n = len(c)
            x, bad = damage(torch.stack([c[:, 2 * i, i] for i in range(3)], 1), with_mask=True)
            j = torch.randint(0, 5, (n,), device="cuda"); j = torch.where(part, j // 2 * 2, j); y = c[torch.arange(n), j]; t = j.float() / 2
            with torch.autocast("cuda", torch.bfloat16): o = net(x, t)
            l1 = ((o["rgb"] - y) ** 2 + 1e-6).sqrt().mean()
            with torch.autocast("cuda", torch.bfloat16): lp = perc(o["rgb"].flip(1) * 2 - 1, y.flip(1) * 2 - 1).mean()
            wl = ((o["warped"] - y) ** 2 + 1e-6).sqrt().mean()       # each exposure, moved to time t, must match
            v = o["flow"]; sm = (v[..., 1:] - v[..., :-1]).abs().mean() + (v[..., 1:, :] - v[..., :-1, :]).abs().mean()
            # the gate may open only where the glass is truly damaged: supervised with the known damage at the target moment
            real = (j % 2 == 0)
            gl = o["gate"].new_zeros(())
            if real.any():
                b = bad[torch.arange(n), j // 2][real][:, None]; g = o["gate"][real].clamp(1e-5, 1 - 1e-5)
                gl = -(b * g.log() * 3 + (1 - b) * (1 - g).log()).mean()
            loss = l1 + .08 * lp + .3 * wl + .002 * sm + .05 * gl
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            if torch.isfinite(gn): opt.step()
            with torch.no_grad():
                d = min(.999, step / (step + 100))
                for p, q in zip(ema.parameters(), net.parameters()): p.lerp_(q, 1 - d)
            step += 1
            if step % 200 == 0:
                print(f"step {step} l1 {l1.item():.4f} lp {lp.item():.3f} warp {wl.item():.4f} gate {o['gate'].mean().item():.3f} true {bad.mean().item():.3f} {step / (time.time() - t0):.1f}it/s", flush=True)
            if step % 2500 == 0 or step == a.steps:
                p, b = evaluate(ema, DataLoader(Clips("val"), 8, num_workers=2)); print(f"EVAL {step} psnr {p:.2f} naive {b:.2f}", flush=True)
                torch.save(dict(model=ema.state_dict(), step=step, psnr=p, args=vars(a)), out / "last.pt")
            if step >= a.steps: break
    print("TRAINDONE")
