"""TriTime: three single-filter exposures in, a full-colour frame at any time t in [0, 2] out.

Channel order is blue, green, red everywhere, so channel index == exposure index == time.

1. A shared encoder describes each exposure (it sees raw and contrast-normalised values,
   because the same cloud has different brightness behind different filters).
2. A coarse-to-fine decoder estimates a velocity field for each exposure. Its flow at time t is
   (i - t) * v_i, so it vanishes at the exposure's own moment by construction.
3. A U-Net fuses the warped evidence into colour.
4. Data consistency: at t == i, channel i IS the scanned glass, except where a learned damage
   gate marks dust or scratches.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def warp(x, flow):
    b, _, h, w = x.shape
    y, xx = torch.meshgrid(torch.arange(h, device=x.device, dtype=torch.float32),
                           torch.arange(w, device=x.device, dtype=torch.float32), indexing="ij")
    f = flow.float()
    gx = (xx + f[:, 0]) * 2 / max(w - 1, 1) - 1
    gy = (y + f[:, 1]) * 2 / max(h - 1, 1) - 1
    return F.grid_sample(x.float(), torch.stack([gx, gy], -1), mode="bilinear", padding_mode="border", align_corners=True)


def resize_flow(f, size):
    r = size[0] / f.shape[-2]
    return F.interpolate(f, size=size, mode="bilinear", align_corners=False) * r


def local_norm(x, k=31):
    m = F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)
    s = (F.avg_pool2d((x - m) ** 2, k, 1, k // 2, count_include_pad=False) + 1e-4).sqrt()
    return ((x - m) / s).clamp(-4, 4) / 2


def conv(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.GELU())


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(conv(c, c), nn.Conv2d(c, c, 3, 1, 1))

    def forward(self, x):
        return x + self.f(x)


def corr(a, b, r):
    """Local correlation of a against b in a (2r+1)^2 window."""
    a, b = F.normalize(a, dim=1), F.normalize(b, dim=1)
    n, c, h, w = a.shape
    return (a[:, :, None] * F.unfold(b, 2 * r + 1, padding=r).view(n, c, -1, h, w)).sum(1)


class TriTime(nn.Module):
    def __init__(self, dims=(48, 80, 112, 144, 176), r=3, key=24):
        super().__init__()
        self.r, L = r, len(dims)
        self.enc = nn.ModuleList()                          # 1/2, 1/4, ... 1/32
        c = 2
        for d in dims:
            self.enc.append(nn.Sequential(conv(c, d, 2), Res(d)))
            c = d
        self.key = nn.ModuleList([nn.Conv2d(d, key, 1) for d in dims])
        self.tag = nn.Parameter(torch.randn(3, dims[-1]) * .02)
        nc = 3 * (2 * r + 1) ** 2
        self.mot, self.up = nn.ModuleList(), nn.ModuleList()
        for i in range(L - 1, -1, -1):                      # coarse to fine; no correlation at 1/2
            hid = 128 if i else 64
            self.mot.append(nn.Sequential(conv(3 * dims[i] + (nc if i else 0) + 7 + (0 if i == L - 1 else 128), hid), Res(hid), Res(hid)))
            self.up.append(nn.Conv2d(hid, 6, 3, 1, 1))
        for u in self.up:
            nn.init.zeros_(u.weight); nn.init.zeros_(u.bias)
        s = (24, 72, 112, 160)                              # full, 1/2, 1/4, 1/8
        self.d = nn.ModuleList([nn.Sequential(conv(13 if k == 0 else s[k - 1] + 3 * dims[k - 1], s[k]), Res(s[k])) for k in range(4)])
        self.pool = nn.AvgPool2d(2)
        self.u = nn.ModuleList([nn.Sequential(conv(s[k + 1] + s[k], s[k]), Res(s[k])) for k in (2, 1, 0)])
        self.out = nn.Conv2d(s[0], 4, 3, 1, 1)              # colour residual + damage gate
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        with torch.no_grad():
            self.out.bias[3] = -4.

    def features(self, x):
        n, _, h, w = x.shape
        z = torch.stack([x, local_norm(x)], 2).reshape(n * 3, 2, h, w)
        out = []
        for i, e in enumerate(self.enc):
            z = e(z)
            if i == len(self.enc) - 1:
                z = z + self.tag.repeat(n, 1)[:, :, None, None]
            out.append(z)
        return out

    def forward(self, x, t, feats=None):
        """x: N,3,H,W in 0..1 (H and W divisible by 32). t: N times in [0, 2]."""
        n, _, H, W = x.shape
        feats = feats or self.features(x)
        k = torch.arange(3, device=x.device)[None] - t[:, None]                # i - t
        ks = k.reshape(n * 3, 1, 1, 1)
        vel = hid = None
        vels = []
        for j, lvl in enumerate(range(len(feats) - 1, -1, -1)):
            f = feats[lvl]; h, w = f.shape[-2:]
            vel = torch.zeros(n, 6, h, w, device=x.device) if vel is None else resize_flow(vel, (h, w))
            wf = warp(f, vel.view(n * 3, 2, h, w) * ks).view(n, 3, -1, h, w)
            z = [wf.flatten(1, 2), vel / 8, t.view(n, 1, 1, 1).expand(n, 1, h, w)]
            if lvl:
                kf = self.key[lvl](wf.flatten(0, 1)).view(n, 3, -1, h, w)
                z += [corr(kf[:, a], kf[:, b], self.r) for a, b in ((0, 1), (1, 2), (0, 2))]
            if hid is not None:
                z.append(F.interpolate(hid, size=(h, w), mode="nearest"))
            hid = self.mot[j](torch.cat(z, 1))
            vel = vel + self.up[j](hid).float()
            vels.append(vel)
        full = resize_flow(vel, (H, W))
        flows = full.view(n * 3, 2, H, W) * ks
        wx = warp(x.reshape(n * 3, 1, H, W), flows).view(n, 3, H, W)
        tt = t.view(n, 1, 1, 1).expand(n, 1, H, W)
        z = torch.cat([wx, x, full / 8, tt], 1)
        skips = []
        for i, d in enumerate(self.d):
            if i:
                ff = feats[i - 1]; h, w = ff.shape[-2:]
                fl = resize_flow(full, (h, w)).view(n * 3, 2, h, w) * ks
                z = torch.cat([self.pool(z), warp(ff, fl).view(n, -1, h, w)], 1)
            z = d(z); skips.append(z)
        for i, u in enumerate(self.u):
            z = u(torch.cat([F.interpolate(z, scale_factor=2, mode="nearest"), skips[2 - i]], 1))
        o = self.out(z).float()
        pred, gate = wx + o[:, :3], torch.sigmoid(o[:, 3:])
        own = (k.abs() < 1e-4).float()[:, :, None, None]                       # which channel is real glass
        rgb = pred * (1 - own) + own * (x * (1 - gate) + pred * gate)
        return dict(rgb=rgb, warped=wx, gate=gate, vels=vels, flow=full)
