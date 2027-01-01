import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parents[1]))
import cv2, numpy as np, torch
from hs.model import TriTime, warp
from hs.plates import split, register
from hs.degrade import damage, tone, passers_by, vivid, dyed_things, far_away, smoke


def test_warp_moves_content():
    x = torch.zeros(1, 1, 32, 32); x[0, 0, 10, 12] = 1
    f = torch.zeros(1, 2, 32, 32); f[:, 0] = 3
    assert warp(x, f)[0, 0, 10, 9] == 1


def test_own_channel_is_the_glass_when_gate_closed():
    net = TriTime().eval(); torch.nn.init.normal_(net.out.weight, std=.05); net.out.weight.data[3] = 0; net.out.bias.data[3] = -30
    x = torch.rand(2, 3, 64, 96)
    for i in range(3):
        o = net(x, torch.full((2,), float(i)))["rgb"]
        assert torch.allclose(o[:, i], x[:, i], atol=1e-5)
        assert not torch.allclose(o[:, (i + 1) % 3], x[:, (i + 1) % 3], atol=1e-3)


def test_register_undoes_shift():
    rng = np.random.default_rng(0); base = cv2.GaussianBlur(rng.random((360, 420)).astype(np.float32), (0, 0), 3)
    base = (base - base.min()) / np.ptp(base)
    b, g, r = register([np.roll(base, (4, -3), (0, 1)), base, np.roll(base, (-5, 6), (0, 1))])
    k = 40
    assert abs(b - g)[k:-k, k:-k].mean() < .02 and abs(r - g)[k:-k, k:-k].mean() < .02


def test_split_order():
    g = np.vstack([np.full((10, 8), v, np.uint8) for v in (10, 20, 30)])
    assert [round(c.mean() * 255) for c in split(g)] == [10, 20, 30]


def test_degrade_range():
    x = torch.rand(2, 5, 3, 64, 64); y = tone(x); z = damage(y[:, 0])
    assert y.shape == x.shape and 0 <= z.min() and z.max() <= 1


def test_passers_by_only_changes_seen_exposures():
    torch.manual_seed(1); x = torch.rand(1, 1, 3, 64, 64).expand(8, 5, 3, 64, 64) * torch.linspace(.2, 1, 8).view(8, 1, 1, 1, 1)
    y, part = passers_by(x, p=1.)
    changed = (y != x).flatten(2).any(2)
    assert part.any() and (~part).any()
    assert not changed[part][:, [0, 2, 4]].all(1).any()      # never in all three exposures
    assert changed[~part][:, 2].all()                         # the others are visible mid-way
    assert (y[~part][:, 0] == y[~part][:, 4]).flatten(1).all(1).any()   # and some of them stand still


def test_damage_mask_marks_damage():
    torch.manual_seed(0); x = torch.full((8, 3, 64, 64), .5); y, m = damage(x, with_mask=True)
    assert 0 < m.mean() < .3 and (y - .5).abs()[m > 0].mean() > 3 * (y - .5).abs()[m == 0].mean()


def test_vivid_is_constant_in_time():
    x = torch.rand(6, 1, 3, 16, 16).expand(6, 5, 3, 16, 16); y = vivid(x)
    assert torch.equal(y[:, 0], y[:, 4]) and not torch.equal(y, x)


def test_dyed_things_stand_still_and_are_strong():
    torch.manual_seed(0); x = torch.full((8, 1, 3, 64, 64), .5).expand(8, 5, 3, 64, 64); y = dyed_things(x, p=1.)
    assert torch.equal(y[:, 0], y[:, 4]) and 0 <= y.min() and y.max() <= 1
    new = (y[:, 0] - x[:, 0]).abs().amax(1) > .1; sat = y[:, 0].amax(1) - y[:, 0].amin(1)
    assert new.flatten(1).any(1).all() and sat[new].mean() > .2


def test_far_away_figures_are_small_and_move():
    torch.manual_seed(0); x = torch.rand(8, 1, 3, 1, 1).expand(8, 5, 3, 128, 128).clone(); y = far_away(x, p=1., most=1)
    hit = ((y - x).abs().amax(2) > .05); assert hit.any() and hit.float().mean() < .1              # a few pixels only
    assert (hit[:, 0] != hit[:, 4]).any()
    assert torch.equal(x, far_away(x, p=0.))


def test_smoke_drifts_and_is_nearly_grey():
    torch.manual_seed(0); x = torch.zeros(8, 5, 3, 128, 128); y = smoke(x, p=1.)
    assert y.min() >= 0 and y.max() <= 1 and (y[:, 0] - y[:, 4]).abs().mean() > .005
    top = y.amax(2); assert ((top - y.amin(2)) <= .14 * top + 1e-5).all()
    assert torch.equal(x, smoke(x, p=0.))
