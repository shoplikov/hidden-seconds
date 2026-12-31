import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parents[1]))
import cv2, numpy as np, torch
from hs.model import TriTime, warp
from hs.plates import split, register
from hs.degrade import damage, tone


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
