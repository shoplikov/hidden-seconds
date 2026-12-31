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
