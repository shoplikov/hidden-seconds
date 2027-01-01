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
_The final benchmark is still running. Its numbers will appear here._
<!-- /results -->

How to read this fairly: the optical-flow baselines are used as published and were not tuned for this task. On damaged
input our network has an advantage, because it was trained on the same kind of simulated damage. The clean columns are the
fair comparison. The full protocol is at the top of [`scripts/evaluate.py`](scripts/evaluate.py).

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
- Background and sources: [docs/HISTORY.md](docs/HISTORY.md).

Code is under the [MIT license](LICENSE). Fonts and ONNX Runtime keep their own licences, included next to the files.
