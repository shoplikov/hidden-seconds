# Working contract

**Project: Hidden Seconds.** Sergei Prokudin-Gorskii shot the Russian Empire (about 1905-1915) on glass plates holding three
exposures in sequence: blue, then green, then red. Everyone aligns them into one colour photo and treats colour ghosting as a defect.
We treat it as time: each plate is a three-frame film. A network (hs/model.py, "TriTime") outputs a full-colour frame at any t in [0, 2]
(t=0 blue exposure, 1 green, 2 red). At t = 0, 1, 2 one channel is the scanned glass itself; the other two are inferred.

## Honest claims (binding for all text)
- The Library of Congress already noted the sequential exposures, computed motion fields to register them, and animated the moon in one plate. Credit it.
- The exact interval between exposures is NOT recorded. Never state seconds as fact. Speeds are "% of frame width per exposure gap".
- Frames between exposures, and two of three channels at each exposure, are inferred by a network. Say so plainly.
- Do not write metric numbers by hand. They come from web/data/metrics.json; show nothing if it is missing.

## Files
- `web/media/<id 5 digits>/`: `ghost.webp` (usual composite), `e0|e1|e2.webp` (grey exposures B, G, R), `f00..f12.webp` (t = 0..2 in 13 steps),
  `speed.webp` (RGBA motion overlay: hue = direction, alpha = speed), `sprite.webp` (13 frames side by side, 320 px wide each)
- `web/media/media.json`: {id: {id,w,h,frames,speed,repaired,preview}}. `preview: true` = stand-in motion, will be replaced.
- `web/data/plates.json`: [{id,title,title_ru,place,region,year,lat,lon,kind,caption,focus:{x,y,w,h}|null,source_url}] in display order; focus is a 0..1 box of the best detail
- `web/data/atlas.json`: [{id,moving,speed}] for all 1,906 plates
- `web/data/metrics.json`: {rows:[{name,label,psnr,ssim,lpips}],by_gap:[{gap,name,psnr}],test_clips,test_videos}
