# The photographer and his plates

## Who he was

Sergei Mikhailovich Prokudin-Gorskii (1863-1944) was a chemist and photographer who studied colour photography in Berlin with Adolf Miethe. From about 1909 to 1915, with support from Tsar Nicholas II, he documented the Russian Empire, using a railway car fitted as a darkroom. He died in Paris. The Library of Congress bought the collection from his heirs in 1948, including 1,902 negatives ([Wikipedia](https://en.wikipedia.org/wiki/Sergey_Prokudin-Gorsky); [collection](https://www.loc.gov/pictures/collection/prok/)).

## How the camera worked

Each scene was recorded three times on one tall glass plate, through blue, green and red filters. Projecting or combining the three through matching filters gives colour ([Library of Congress exhibit](https://www.loc.gov/exhibits/empire/making.html)). His field camera is not documented. It was probably similar to the Miethe-Bermpohl design, which moves the plate down between exposures ([Wikipedia](https://en.wikipedia.org/wiki/Sergey_Prokudin-Gorsky)).

## Order and interval

The order is blue, then green, then red. This is inferred from the negatives, not from a surviving camera manual.

**The interval between exposures was not recorded.** Accounts of exposure length differ. Blaise Agüera y Arcas used the Moon's movement in one plate to estimate that a full sequence took more than a minute. A note in the [Wikipedia article](https://en.wikipedia.org/wiki/Sergey_Prokudin-Gorsky) points out that this plate may have been unusually slow. The estimate should not be applied to other plates. This project therefore measures motion as a percentage of frame width per exposure gap, not per second.

## What the Library of Congress already did

Noticing that things moved between exposures is not new. In 2004 Agüera y Arcas made colour composites of the whole collection for the Library. His method aligns red and blue to green, and can add local warping driven by estimated motion. He also animated the Moon from one plate ([essay](https://www.loc.gov/collections/prokudin-gorskii/articles-and-essays/color-photography-method/reconstructing-prokudin-gorskiis-color-photography-in-software); [process summary](https://www.loc.gov/pictures/collection/prok/process.html)).

## Related work

- **Plate alignment.** Most public work we found searches for shifts between the channels, often as coursework. Some adds optical flow for local warping ([example](https://www.andrew.cmu.edu/course/16-726-sp24/projects/chiyuanf/proj1/)). A short search found no paper on learned alignment made for these plates; that does not prove none exists.
- **Optical flow.** [RAFT](https://arxiv.org/abs/2003.12039) is a widely used learned estimator of per-pixel motion.
- **Frame interpolation.** [Super SloMo](https://arxiv.org/abs/1712.00080), [RIFE](https://arxiv.org/abs/2011.06294) and [FILM](https://arxiv.org/abs/2202.04901) synthesise frames between video frames. They assume full-colour inputs, whereas each exposure here holds only one colour channel.

## What this project adds, and its limits

It treats each plate as a very short three-frame film. Frames between exposures, and two of the three colour channels at each exposure, are inferred by a network. They are plausible reconstructions, not recordings.
