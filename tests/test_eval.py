import json, sys; from pathlib import Path
ROOT = Path(__file__).parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import cv2, numpy as np, pytest, torch
import evaluate as ev
from hs import baselines as bl
from hs.model import TriTime

torch.set_num_threads(4)
V = (7, -4)                                             # pixels per exposure gap (x, y)


def moving_clip(seed, h=160, w=192, v=V):
    """Five B,G,R frames of one translating texture, at t = 0, .5, 1, 1.5, 2. Filters differ in brightness."""
    rng = np.random.default_rng(seed)
    noise = lambda s: cv2.GaussianBlur(rng.standard_normal((h + 80, w + 80)).astype(np.float32), (0, 0), s)
    lum = sum(noise(s) / noise(s).std() for s in (2, 5, 11))
    tex = np.dstack([np.clip(m + g * (lum + .25 * noise(4) / .07) / 9, 0, 1) for m, g in ((.45, .8), (.5, 1.), (.55, .9))])
    frames = []
    for t in ev.TIMES:
        M = np.float32([[1, 0, v[0] * t - 40], [0, 1, v[1] * t - 40]])
        frames.append(cv2.warpAffine(tex.astype(np.float32), M, (w, h), flags=cv2.INTER_CUBIC))
    return np.clip(np.stack(frames) * 255 + .5, 0, 255).astype(np.uint8)


def tensors(clip):
    c = torch.from_numpy(clip).permute(0, 3, 1, 2).float() / 255
    return c, torch.stack([c[2 * i, i] for i in range(3)])[None]


def inner(a, k=24):
    return a[..., k:-k, k:-k]


@pytest.mark.parametrize("name,margin", [("dis", 8), ("raft", 8), ("raft_raw", 8)])
def test_flow_baseline_beats_naive_at_every_t(name, margin):
    c, x = tensors(moving_clip(0))
    _, prepare, run = bl.BASELINES[name]
    try:
        flows = prepare(x)
    except OSError as e:
        pytest.skip(f"RAFT weights unavailable: {e}")
    for j, t in enumerate(ev.TIMES):
        good = ev.psnr(inner(run(x, t, flows)), inner(c[j:j + 1])).item()
        bad = ev.psnr(inner(bl.naive(x, t)), inner(c[j:j + 1])).item()
        assert good > bad + margin, (name, t, good, bad)


def test_motion_is_anchored_on_each_exposure():
    """Exact flows of a constant motion must give (i - t) * v towards exposure i, for every t."""
    x = torch.rand(1, 3, 64, 64)
    v = torch.tensor([3., -2.]).view(1, 2, 1, 1).expand(1, 2, 64, 64)
    flows = (v, -v, v, -v)
    for t in (0, .3, .5, 1, 1.4, 1.999, 2):
        for i, f in enumerate(bl.motion(t, flows, x)):
            assert torch.allclose(f, (i - t) * v, atol=1e-4), (t, i)
    for i in range(3):
        assert torch.allclose(bl.render(x, i, flows)[:, i], x[:, i], atol=1e-5)
    both = bl.render(x.repeat(2, 1, 1, 1), torch.tensor([.5, 1.5]), tuple(f.repeat(2, 1, 1, 1) for f in flows))
    assert torch.allclose(both[1:], bl.render(x, 1.5, flows))


def test_metric_sanity():
    a = torch.rand(2, 3, 48, 64) * .5
    assert torch.allclose(ev.psnr(a, a), torch.tensor([100., 100.]))
    assert torch.allclose(ev.psnr(a, a + .1), torch.tensor([20., 20.]), atol=1e-4)
    assert torch.allclose(ev.ssim_map(a, a), torch.ones(2, 3, 38, 54), atol=1e-5)
    assert ev.ssim_map(a, torch.rand_like(a)).mean() < .2
    mask = torch.zeros(2, 1, 48, 64); mask[0, :, :24] = 1
    b = a.clone(); b[:, :, 24:] += .3; b[:, :, :24] += .1
    m = ev.psnr(a, b, mask)
    assert abs(m[0].item() - 20) < 1e-3 and torch.isnan(m[1])


def test_psnr_is_averaged_per_image_and_bootstrapped_over_videos():
    tab = np.array([[10., 10], [10, 10], [10, 10], [40, 40]])
    draws = np.random.default_rng(0).integers(0, 2, (500, 2))
    mean, ci, n = ev.mean_ci(tab, np.array([0, 0, 0, 1]), draws)
    assert (mean, ci, n) == (17.5, [10, 40], 8)


def test_degradation_is_fixed_per_clip():
    x = torch.rand(3, 64, 64); state = torch.random.get_rng_state()
    a, b = ev.degrade(x, dict(file="v", row=0), 1), ev.degrade(x, dict(file="v", row=0), 1)
    assert torch.equal(a, b) and not torch.equal(a, ev.degrade(x, dict(file="v", row=1), 1))
    assert torch.equal(state, torch.random.get_rng_state())


def test_evaluate_end_to_end(tmp_path):
    (tmp_path / "clips").mkdir(); index = []
    for k in range(3):
        v = f"video{k}"
        np.save(tmp_path / "clips" / f"{v}.npy", np.stack([moving_clip(10 * k + i, 128, 160)[..., ::-1] for i in range(2)]))  # stored RGB
        index += [dict(file=v, row=i, video=v, gap=(.3, .7, 1.5)[k], exposure=0, moving=.5, test=k < 2) for i in range(2)]
    (tmp_path / "clips.json").write_text(json.dumps(index + index[:1]))   # a repeated entry must not count twice
    torch.save(dict(model=TriTime().state_dict(), step=0), tmp_path / "m.pt")
    out = tmp_path / "web" / "metrics.json"
    ev.main(["--data", str(tmp_path), "--ckpts", f"ours={tmp_path / 'm.pt'}", "--out", str(out),
             "--methods", "naive", "dis", "--bs", "3", "--boot", "200", "--device", "cpu"])
    m = json.loads(out.read_text())
    assert [r["name"] for r in m["rows"]] == ["naive", "dis", "ours"]
    assert (m["test_clips"], m["test_videos"]) == (4, 2)
    assert {(g["gap"], g["name"]) for g in m["by_gap"]} == {(g, n) for g in ("0.25-0.5 s", "0.5-1 s") for n in ("naive", "dis", "ours")}
    for r in m["rows"]:
        for cond in ev.CONDITIONS:
            for sub in ("overall", "exposures", "between", "moving"):
                e = r[cond][sub]
                assert e["psnr_ci"][0] <= e["psnr"] <= e["psnr_ci"][1] and e["n"] > 0
    by = {r["name"]: r for r in m["rows"]}
    assert by["dis"]["psnr"] > by["naive"]["psnr"] + 5
    assert m["ours_vs_best_baseline"]["best_baseline"] == "dis"
    for cond in ev.CONDITIONS:                             # each cell is measured against its own best baseline
        for sub, e in m["ours_vs_best_baseline"][cond].items():
            top = max(("naive", "dis"), key=lambda n: by[n][cond][sub]["psnr"])
            assert e["baseline"] == top
            assert abs(e["psnr"] - (by["ours"][cond][sub]["psnr"] - by[top][cond][sub]["psnr"])) < 1e-3
    items = m["strips"]["items"]                           # two videos, one strip each; an untrained net wins nowhere
    assert {s["kind"] for s in items} == {"hardest"}
    assert len(items) == 2 and all((out.parent / s["file"]).exists() for s in items)
    assert cv2.imread(str(out.parent / items[0]["file"])).shape == (128, 4 * 160 + 18, 3)
