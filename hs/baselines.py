"""Classical and off-the-shelf rivals of TriTime.

Every baseline takes x (N,3,H,W in 0..1; channels are the blue, green and red exposures, taken at
t = 0, 1, 2) and t (a number or N numbers in [0, 2]) and returns colour (N,3,H,W, same order) at time t.

  naive     stack the three exposures, the usual practice; t is ignored
  dis       DIS optical flow on contrast-normalised exposures, then warp
  raft      torchvision RAFT-large (pretrained) on contrast-normalised exposures, then warp
  raft_raw  the same RAFT without the contrast normalisation

Motion model (occlusion-agnostic, linear between neighbouring exposures): flows are computed both
ways for blue<->green and green<->red. Inside the segment [a, a+1] the flows from time t back to the
two bounding exposures follow Jiang et al., "Super SloMo" (CVPR 2018):
    F_t->a = -(1-s) s F_ab + s^2 F_ba,   F_t->b = (1-s)^2 F_ab - s (1-s) F_ba,   s = t - a
The third exposure is reached through green: F_t->c = F_t->g + F_g->c sampled at p + F_t->g.
So at t = 0, 1, 2 the flow to the exposure's own channel is exactly zero (it is the glass itself).

Flows depend only on x: compute them once with `prepare` and reuse them for every t.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from hs.model import local_norm, warp

PAIRS = ((0, 1), (1, 0), (1, 2), (2, 1))          # order of the four flows
RAFT_UPDATES = 32                                 # as the authors use on Sintel; torchvision's default is only 12
_raft = {}


def _times(t, x):
    return torch.as_tensor(t, dtype=torch.float32, device=x.device).reshape(-1).expand(len(x))


def motion(t, flows, x):
    """Backward flows from time t to the blue, green and red exposures, each N,2,H,W."""
    f01, f10, f12, f21 = (f.float() for f in flows)
    t = _times(t, x).view(-1, 1, 1, 1)
    first = t < 1
    s = torch.where(first, t, t - 1)
    ab, ba = torch.where(first, f01, f12), torch.where(first, f10, f21)
    ta = -(1 - s) * s * ab + s * s * ba
    tb = (1 - s) ** 2 * ab - s * (1 - s) * ba
    tg = torch.where(first, tb, ta)                               # to green
    gc = torch.where(first, f12, f10)                             # green to the third exposure
    tc = tg + warp(gc, tg)
    return (torch.where(first, ta, tc), tg, torch.where(first, tc, tb))


def render(x, t, flows):
    return torch.cat([warp(x[:, i:i + 1], f) for i, f in enumerate(motion(t, flows, x))], 1)


def dis_flows(x):
    """DIS needs 8-bit images: local_norm's range [-2, 2] is mapped linearly to [0, 255]."""
    g = ((local_norm(x.float()) / 4 + .5) * 255).round().clamp(0, 255).byte().cpu().numpy()
    d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    out = []
    for a, b in PAIRS:
        f = np.stack([d.calc(np.ascontiguousarray(s[a]), np.ascontiguousarray(s[b]), None) for s in g])
        out.append(torch.from_numpy(f).permute(0, 3, 1, 2).to(x.device))
    return tuple(out)


def raft_model(device):
    """torchvision RAFT-large with its default (C+T+S+K+H) weights; downloaded on first use."""
    key = str(device)
    if key not in _raft:
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        _raft[key] = raft_large(weights=Raft_Large_Weights.DEFAULT).to(device).eval().requires_grad_(False)
    return _raft[key]


@torch.no_grad()
def raft_flows(x, normalise=True):
    n, _, h, w = x.shape
    g = local_norm(x.float()) / 2 if normalise else x.float() * 2 - 1          # RAFT expects [-1, 1]
    g1 = torch.cat([g[:, a:a + 1] for a, _ in PAIRS]).expand(-1, 3, -1, -1)
    g2 = torch.cat([g[:, b:b + 1] for _, b in PAIRS]).expand(-1, 3, -1, -1)
    # sides must be multiples of 8 and at least 128
    ph, pw = max(128, -(-h // 8) * 8) - h, max(128, -(-w // 8) * 8) - w
    pad = lambda z: F.pad(z, (0, pw, 0, ph), mode="replicate")
    flow = raft_model(x.device)(pad(g1), pad(g2), num_flow_updates=RAFT_UPDATES)[-1][..., :h, :w]
    return tuple(flow.split(n))


def naive(x, t, flows=None):
    return x.clone()


def dis(x, t, flows=None):
    return render(x, t, flows or dis_flows(x))


def raft(x, t, flows=None):
    return render(x, t, flows or raft_flows(x))


def raft_raw(x, t, flows=None):
    return render(x, t, flows or raft_flows(x, normalise=False))


# name -> (label, prepare(x) -> flows, method(x, t, flows) -> colour)
BASELINES = {
    "naive": ("Naive stack (standard practice)", lambda x: None, naive),
    "dis": ("DIS optical flow + warp", dis_flows, dis),
    "raft": ("RAFT-large + warp", raft_flows, raft),
    "raft_raw": ("RAFT-large + warp, no contrast normalisation", lambda x: raft_flows(x, False), raft_raw),
}
