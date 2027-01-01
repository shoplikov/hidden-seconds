<div align="center">

# Hidden Seconds

**The colour fringes in 110-year-old photographs are time. This network plays it back.**

[Open the site](https://shoplikov.github.io/hidden-seconds/) · [How it works](#how-it-works) · [Results](#results) · [Limits](#limits)

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Browser](https://img.shields.io/badge/runs_in-the_browser-005A9C?logo=webgpu&logoColor=white)
![License](https://img.shields.io/badge/code-MIT-2ea44f)

</div>

Around 1905 to 1915 Sergei Prokudin-Gorskii photographed the Russian Empire in colour. His camera took three grey
pictures on one glass plate, one after another, through a blue, a green and a red filter. Stack them and you get colour.
Anything that moved between the three gets coloured ghosts.

Those ghosts are normally treated as a defect to clean up. Here they are the signal: each plate is a film with three
frames, each seen in one colour only. **TriTime**, a network with 10 million weights, turns a plate into a full-colour
picture at any moment from the first exposure to the last.

```mermaid
flowchart LR
    B["Exposure 1<br/>blue"] --> N["TriTime"]
    G["Exposure 2<br/>green"] --> N
    R["Exposure 3<br/>red"] --> N
    T["Any time t<br/>from 0 to 2"] --> N
    N ==> F["Full-colour<br/>frame at t"]
    classDef net fill:#4f46e5,stroke:#312e81,color:#fff
    class N net
```

## What is here

| Part | What it does |
|---|---|
| [Plate viewer](https://shoplikov.github.io/hidden-seconds/) | Scrub through time in selected plates, compare with the usual composite, zoom in |
| Planes from orbit | The same colour ghosts in satellite images, turned into speeds and checked against flight records |
| Archive map | All 1,906 plates in the Library of Congress set used here, sorted by how much moved |
| Webcam plate | Takes three exposures with your camera and restores the motion on your own device |
| `hs/` | The model, plate alignment, damage simulation and baselines |
| `scripts/` | Survey, training data, training, benchmark, export |

## How it works

**No one has the true answer for a 1910 plate, so the training data is made from modern video.** Take blue from one
moment, green from a later one and red from a later one still. The result has the same ghosts as a plate, and the true
frames are known. Dust, scratches, fading and uneven exposure are added, along with drifting smoke, tiny distant figures and
people who appear in only one exposure.

```mermaid
flowchart LR
    V["Modern video"] --> S["Keep one colour<br/>per moment"]
    S --> D["Add age<br/>and damage"]
    D --> N["TriTime"]
    N --> L["Compare"]
    V -. "true frames" .-> L
    classDef net fill:#4f46e5,stroke:#312e81,color:#fff
    class N net
```

Inside the network:

```mermaid
flowchart TD
    X["Three exposures"] --> E["Shared encoder<br/>5 scales"]
    E --> M["Motion, coarse to fine<br/>one velocity field each"]
    M --> W["Move each exposure<br/>to time t"]
    W --> U["Fusion U-Net<br/>adds missing colour"]
    U --> C["Put the real<br/>glass back"]
    X -. "scanned channel" .-> C
    C ==> F["Frame at t"]
    classDef net fill:#4f46e5,stroke:#312e81,color:#fff
    class E,M,U net
```

- **Motion is zero at its own moment by design.** Exposure `i` moves by `(i - t) * v_i`, so it stays put when `t = i`.
- **Motion hints during training only.** Every third step, RAFT looks at the true colour frames and hints at where things
  moved. The finished network never uses RAFT.
- **Brightness cannot be trusted.** A red shirt is bright through one filter and dark through another. The encoder sees
  each exposure twice, raw and with local contrast normalised.
- **The glass wins.** At `t = 0, 1, 2` one colour channel is the scan itself. A small gate may override it only where
  it finds dust or scratches, and that gate is trained on known damage.

## Results

<!-- results -->
Measured on 322 clips from 175 videos that were not used in training. PSNR and SSIM: higher is better. LPIPS: lower is better.

| Method | PSNR | SSIM | LPIPS | PSNR, moving parts | PSNR, damaged input |
|---|---|---|---|---|---|
| Naive stack (standard practice) | 29.16 | 0.913 | 0.101 | 20.31 | 23.19 |
| DIS optical flow + warp | 30.21 | 0.921 | 0.090 | 23.21 | 24.17 |
| RAFT-large + warp | 30.53 | 0.928 | 0.089 | 22.26 | 24.11 |
| RAFT-large + warp, no contrast normalisation | 30.47 | 0.928 | 0.088 | 22.26 | 24.08 |
| **TriTime (ours)** | **34.75** | **0.961** | **0.037** | **27.30** | **27.67** |
| TriTime: noflow | 34.28 | 0.958 | 0.040 | 26.61 | 27.40 |
<!-- /results -->

The motion step adds 0.5 dB on average and 0.7 dB on moving parts. For gaps over 2 seconds it adds nothing. Most of the gain over the
baselines comes from learning to fill in the missing colours. Each version was trained once, so small differences are not certain.

How to read this fairly: the optical-flow baselines are used as published and were not tuned for this task. On damaged
input our network has an advantage, because it was trained on the same kind of simulated damage. The clean columns are the
fair comparison. The full protocol is at the top of [`scripts/evaluate.py`](scripts/evaluate.py).

### The same ghosts from orbit

The Sentinel-2 satellite records blue, green and red about half a second apart, so a flying plane is printed three times.
There the clock is known, and the gap between the ghosts gives the speed. The method was fixed on one image and then run
once on 108 others from three days, against public [adsb.lol](https://github.com/adsblol/globe_history_2026) flight records.

| Planes compared | Typical speed error | Within 10% | Typical direction error |
|---|---|---|---|
| 512 | 2.6% | 92% | 0.8° |

- The height used for the parallax correction comes from the flight record. With a fixed guess of 11 km the typical error is 4.2%.
- The detector marked 1,287 spots and 740 had no flight record. The ones inspected were false alarms, mostly clouds and roofs.
- 40 planes were off by more than 10%. For 32 the colour order was read backwards near the edge of a detector strip.
- Speeds come from the distance between the ghosts. The plate network, unchanged, is used to remove the ghosts. It works at
  the three recorded moments and fails between them, because the planes are tiny and jump far.
- Measuring aircraft this way is known, see [Heiselberg 2019](https://www.mdpi.com/1424-8220/19/13/2873).

Code: [`scripts/satellite.py`](scripts/satellite.py), [`scripts/satellite_net.py`](scripts/satellite_net.py).

## Quick start

```bash
git clone https://github.com/shoplikov/hidden-seconds
cd hidden-seconds
python3 -m http.server --directory web 8000
```

Open `http://localhost:8000`. The site is static and has no build step.

To run the tests:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests
```

<details>
<summary>Train it again from scratch</summary>

One 24 GB GPU is enough. The scripts expect source videos as `.mp4` files in `data/videos/`.

```bash
python scripts/survey.py          # download and score all plates
python scripts/prepare.py 6       # videos to five-moment training clips, 6 processes
python scripts/train.py --name main --steps 40000
python scripts/train.py --name noflow --steps 40000 --noflow
python scripts/split_check.py     # drop test clips that resemble training clips
python scripts/evaluate.py --ckpts ours=runs/main/last.pt noflow=runs/noflow/last.pt --data data/final --out web/data/metrics.json
python scripts/export_onnx.py web/model/tritime.onnx runs/main/last.pt
```

</details>

## Limits

- **Much of each frame is inferred.** At the three exposures, one colour channel is measured and two are predicted.
  Between exposures the whole frame is predicted. This is a plausible reconstruction, not a historical record.
- **The time between exposures was not recorded.** The site gives speeds as a share of the frame width per exposure gap,
  never per second.
- **Something seen in a single exposure has no known colour.** A person who walked through during the green exposure
  comes out nearly grey.
- **It learned from modern stock video,** so fast or unusual motion can come out blurred or wrong.

## Credits

- Plates: [Prokudin-Gorskii Collection](https://www.loc.gov/pictures/collection/prok/), Library of Congress, Prints and
  Photographs Division. The Library had already described the
  [sequential exposures](https://www.loc.gov/exhibits/empire/making.html). In a
  [Library essay](https://www.loc.gov/collections/prokudin-gorskii/articles-and-essays/color-photography-method/reconstructing-prokudin-gorskiis-color-photography-in-software),
  Blaise Agüera y Arcas computed motion fields to register the plates and animated the moon in one of them.
- Training video: stock clips from Pexels.
- Baseline optical flow: [RAFT](https://arxiv.org/abs/2003.12039) and DIS (OpenCV).
- Satellite images: modified Copernicus Sentinel data 2026. Flight records: adsb.lol, Open Database License.
- Background and sources: [docs/HISTORY.md](docs/HISTORY.md).

Code is under the [MIT license](LICENSE). Fonts and ONNX Runtime keep their own licences, included next to the files.
