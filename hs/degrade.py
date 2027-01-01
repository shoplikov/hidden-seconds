"""Make clean video look like a scanned 1911 plate. Runs on the GPU."""
import torch
import torch.nn.functional as F


def tone(clip):
    """Per-filter exposure and contrast. Applied to input AND target: it is not a defect to undo."""
    n = clip.shape[0]; d = clip.device
    gain = 1 + .3 * (torch.rand(n, 1, 3, 1, 1, device=d) * 2 - 1)
    gamma = 2 ** (.6 * (torch.rand(n, 1, 3, 1, 1, device=d) * 2 - 1))
    return (clip.clamp(1e-4, 1) ** gamma * gain).clamp(0, 1)


def damage(x, with_mask=False):
    n, c, h, w = x.shape; d = x.device
    # leftover registration error, under two pixels
    th = torch.eye(2, 3, device=d).repeat(n * c, 1, 1)
    th[:, :, :2] += torch.randn(n * c, 2, 2, device=d) * .0015
    th[:, :, 2] += torch.randn(n * c, 2, device=d) * .9 * 2 / w
    x = F.grid_sample(x.reshape(n * c, 1, h, w), F.affine_grid(th, (n * c, 1, h, w), align_corners=False),
                      padding_mode="border", align_corners=False).view(n, c, h, w)
    # each filter focuses a little differently
    b = torch.rand(n, c, 1, 1, device=d) * .8
    x = x * (1 - b) + b * F.avg_pool2d(F.pad(x, (1,) * 4, mode="replicate"), 3, 1)
    # uneven emulsion, grain
    lo = F.interpolate(torch.randn(n, c, 4, 4, device=d), size=(h, w), mode="bicubic")
    x = x * (1 + .06 * torch.rand(n, 1, 1, 1, device=d) * lo)
    x = x + torch.randn_like(x) * .03 * torch.rand(n, 1, 1, 1, device=d)
    # dust specks and blotches, independent per exposure
    s = F.interpolate(torch.rand(n, c, h // 4, w // 4, device=d), size=(h, w), mode="bicubic")
    s2 = F.interpolate(torch.rand(n, c, h // 16, w // 16, device=d), size=(h, w), mode="bicubic")
    on = (torch.rand(n, 1, 1, 1, device=d) < .6).float()
    m = (((s - 1.0) * 14).clamp(0, 1) + ((s2 - 1.03) * 14).clamp(0, 1)).clamp(0, 1) * on
    x = x * (1 - m) + m * (torch.rand(n, c, 1, 1, device=d) > .4).float()
    # thin scratches
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=d), torch.linspace(-1, 1, w, device=d), indexing="ij")
    a = torch.rand(n, c, 1, 1, device=d) * 3.1416; o = torch.rand(n, c, 1, 1, device=d) * 2 - 1
    dist = (xx * a.cos() + yy * a.sin() + .06 * torch.sin(3 * yy + 6 * o) - o).abs() * w / 2
    sc = (1.2 - dist).clamp(0, 1) * (torch.rand(n, c, 1, 1, device=d) < .12)
    x = (x * (1 - sc) + sc * .95).clamp(0, 1)
    return (x, (torch.maximum(m, sc.float()) > .3).float()) if with_mask else x


def vivid(clip):
    """Stronger and different colours, the same at every moment. Without this the network can mistake a still
    red cloth for something that was only there during the red exposure."""
    n = clip.shape[0]; d = clip.device
    grey = clip.mean(2, keepdim=True); s = 1 + 1.6 * torch.rand(n, 1, 1, 1, 1, device=d) ** 2
    out = (grey + s * (clip - grey)).clamp(0, 1)
    perm = torch.stack([torch.randperm(3, device=d) if torch.rand(()) < .3 else torch.arange(3, device=d) for _ in range(n)])
    return torch.gather(out, 2, perm[:, None, :, None, None].expand_as(out))


def dyed_things(clip, p=.6, most=3):
    """Paste still objects in strong dyes, plain or striped. A red cloth is dark through two of the filters, which looks
    a lot like something seen only once. On the plates such cloth is common and real one-exposure visitors are rare."""
    n, k, _, h, w = clip.shape; d = clip.device
    yy, xx = torch.meshgrid(torch.arange(h, device=d).float(), torch.arange(w, device=d).float(), indexing="ij")
    pick = torch.rand(n, device=d) < p; out = clip
    for j in range(most):
        r = lambda lo, hi: (torch.rand(n, device=d) * (hi - lo) + lo)[:, None, None]
        on = pick if j == 0 else pick & (torch.rand(n, device=d) < .5)
        a = r(-.5, .5) * 3.14 * (r(0, 1) < .5); x, y = xx[None] - r(.05, .95) * w, yy[None] - r(.05, .95) * h
        u, v = (x * a.cos() + y * a.sin()) / (r(.03, .3) * h), (y * a.cos() - x * a.sin()) / (r(.03, .3) * h)
        m = ((1 - u.abs() ** r(2, 9) - v.abs() ** r(2, 9)) * r(3, 30)).clamp(0, 1) * on[:, None, None]
        strong = torch.where(torch.rand(n, 3, 4, device=d) < .5, torch.rand(n, 3, 4, device=d) * .25, .55 + .45 * torch.rand(n, 3, 4, device=d))
        band = ((u * r(.5, 4) + 50).floor().long() % 4) * (r(0, 1) < .5)               # half of them striped
        dye = torch.gather(strong, 2, band.flatten(1)[:, None].expand(n, 3, h * w)).view(n, 3, h, w)
        tex = clip.roll(j + 1, 0)[:, 0].mean(1, keepdim=True) * .7 + .3
        out = out * (1 - m[:, None, None]) + (tex * dye * m[:, None])[:, None]
    return out


def passers_by(clip, p=.35, reach=70):
    """Paste moving figures cut from other clips. Some cross the frame, some stand still in vivid colour, and some exist
    in only some exposures, like people who walked in or out between two filters. Returns the clip and a flag: exposure moments only."""
    n, k, _, h, w = clip.shape; d = clip.device
    pick = torch.rand(n, device=d) < p; part = pick & (torch.rand(n, device=d) < .2)
    r = lambda lo, hi: (torch.rand(n, device=d) * (hi - lo) + lo)
    tall = r(.25, .75) * h; wide = tall * r(.22, .5); cx, cy = r(.1, .9) * w, r(.35, .9) * h
    vx, vy = r(-1, 1) * reach, r(-.15, .15) * reach
    still = ~part & (torch.rand(n, device=d) < .4)                      # vivid things that do not move at all
    vx, vy = torch.where(still, 0., vx), torch.where(still, 0., vy)
    dye = torch.where((still | (torch.rand(n, device=d) < .4))[:, None], torch.rand(n, 3, device=d) ** .7, 1.)[:, :, None, None]
    on = torch.ones(n, k, device=d)
    code = torch.randint(1, 7, (n,), device=d)                          # which of the three exposures see the figure
    for i in range(3):
        on[:, 2 * i] = torch.where(part, ((code >> i) & 1).float(), on[:, 2 * i])
    src = clip.roll(1, 0)[:, 0] * dye
    yy, xx = torch.meshgrid(torch.arange(h, device=d).float(), torch.arange(w, device=d).float(), indexing="ij")
    out = []
    for f in range(k):
        t = f / 2 - 1; x0, y0 = cx + vx * t, cy + vy * t
        u, v = (xx[None] - x0[:, None, None]) / wide[:, None, None], (yy[None] - y0[:, None, None]) / tall[:, None, None]
        wob = .06 * torch.sin(9 * v + cx[:, None, None])
        body = 1 - ((u + wob) / .5).abs() ** 3 - ((v - .12) / .38).abs() ** 3
        head = .16 ** 2 - ((u * wide[:, None, None] / tall[:, None, None]) ** 2 * 2.2 + (v + .34) ** 2)
        m = torch.maximum((body * 12).clamp(0, 1), (head * 400).clamp(0, 1)) * (on[:, f] * pick)[:, None, None]
        g = torch.stack([(xx[None] - (vx * t)[:, None, None]) * 2 / (w - 1) - 1, (yy[None] - (vy * t)[:, None, None]) * 2 / (h - 1) - 1], -1)
        tex = F.grid_sample(src, g, padding_mode="reflection", align_corners=True)
        out.append(clip[:, f] * (1 - m[:, None]) + tex * m[:, None])
    return torch.stack(out, 1), part
