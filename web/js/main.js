import { $, json } from './util.js';
import { hero } from './hero.js';
import { plate } from './plate.js';
import { viewer } from './viewer.js';
import { atlas } from './atlas.js';
import { how } from './how.js';
import { orbit } from './orbit.js';

const fail = where => e => console.warn(where, e);

hero($('#top')).catch(fail('opening'));
try { plate($('#plate')); } catch (e) { fail('plate')(e); }

const [list, files, all, metrics, sky] = await Promise.all(['data/plates.json', 'media/media.json', 'data/atlas.json', 'data/metrics.json', 'data/satellite.json'].map(json));

// A plate is shown when its pictures exist. Text from plates.json wins, sizes come from media.json.
const seen = new Set(), plates = [];
for (const p of list || []) { const m = files?.[p.id]; if (m && !seen.has(+p.id)) { seen.add(+p.id); plates.push({ ...m, ...p, title: p.title || 'Plate ' + p.id, id: +p.id, speed: m.speed, repaired: m.repaired, preview: m.preview, w: m.w, h: m.h, frames: m.frames || 13 }); } }
for (const m of Object.values(files || {})) if (!seen.has(+m.id)) plates.push({ title: 'Plate ' + m.id, ...m, id: +m.id, frames: m.frames || 13 });

let v = null;
if (plates.length) { try { v = viewer($('#viewer'), plates); } catch (e) { fail('viewer')(e); } } else $('#viewer').hidden = true;
if (all?.length) {
  document.querySelectorAll('.count').forEach(n => { n.textContent = all.length.toLocaleString('en'); });
  try { atlas($('#archive'), all, plates, (id, o) => v?.open(id, o)); } catch (e) { fail('archive')(e); }
} else $('#archive').hidden = true;
try { how($('#how'), plates, metrics); } catch (e) { fail('how')(e); }

if (sky) { document.querySelectorAll('.sky-only').forEach(n => { n.hidden = false; }); $('[data-sky]').textContent = sky.sum.all; const o = $('#orbit'); o.hidden = false; $('.to-orbit').hidden = false; try { orbit(o, sky); } catch (e) { fail('satellite')(e); } }

// The webcam section belongs to js/live.js. Its menu link appears when the section does.
const live = $('#live'), link = $('.to-live'), sync = () => { link.hidden = live.hidden; };
new MutationObserver(sync).observe(live, { attributes: true, attributeFilter: ['hidden'] }); sync();

document.documentElement.dataset.ready = '1';

// Webcam demo: shown only when the network file is on the server and the browser can run it.
if (window.Worker && window.WebAssembly) {
  fetch('model/tritime.onnx', { method: 'HEAD' }).then(async r => {
    if (r.ok) (await import('./live.js')).mountLive(live);
  }).catch(() => {});
}
