# Site notes for developers

Static page, plain ES modules, no build step. Serve the folder: `python3 -m http.server --directory web 8000`.
All paths are relative, so it works from a subfolder such as GitHub Pages.

| File | Job |
|---|---|
| `js/hero.js` | Opening. One number `p` (0 to 1) is the scroll position of `#top`. Holding the button only scrolls. |
| `js/plate.js` | Three exposures slide together, drawn as added blue, green and red light. |
| `js/viewer.js` | Plate viewer: frames with crossfade, scrubber, modes, zoom, pan, full screen, `#plate-00933` links. |
| `js/atlas.js` | All plates from `data/atlas.json` on one canvas. |
| `js/how.js` | Training trick drawing, network steps, results chart. |
| `js/util.js` | Shared helpers. `loop()` draws only while the element is on screen. |

## Data
- A plate appears when it is in `media/media.json`. Order and text come from `data/plates.json`; plates without text go last.
- `preview: true` in `media.json` shows a note on the card that the motion is a stand-in. It goes away when the flag does.
- `data/metrics.json` missing or empty: the results section stays hidden (the browser logs one 404). Highlighted row: the first with `kind: "model"`.
- `atlas.json` speeds are pixels in the small survey scans, about 396 px wide. `SURVEY_WIDTH` in `atlas.js` turns them into % of frame width. Change it if the file changes units.

## Opening pictures
The opening and the plate section use plate 933 with the scanned exposures `e0..e2` only, so nothing there is made by the network.
`css/img/detail-e0..e2.webp` are a sharper crop of the same exposures, cut from the full-size scan and aligned to `media/00933/e*.webp`.
They cover x 0 to 860 and y 540 to 1088 of the 1280 x 1088 picture. If plate 933 is exported again with another crop, cut them again
(or the detail will not line up with the whole plate).

## Links
The menu, the skip link and `#plate-NNNNN` land on the plate strip (`#run`), so the picture and its controls are on one screen.

## Webcam section
`<section id="live" hidden>` is empty. `js/live.js` only exports `mountLive(section)`, which fills the section and removes `hidden`, so
it has to be called (for example from `js/main.js`) once `model/tritime.onnx` exists. The menu link shows up by itself. Class `dark` or `table` on the section and a `.wrap` div inside give it the page style.

## Colour
Blue, green and red mean exposure 1, 2 and 3 and nothing else. Charts use ink and grey.

## Fonts
Sofia Sans, Sofia Sans Extra Condensed and Old Standard TT, SIL Open Font License, texts in `fonts/`.
