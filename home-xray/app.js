import { SYSTEMS, CONFIDENCE, COMPONENTS, SCENARIOS } from './data.js';
import { createPhotoView } from './photo.js';

const $ = id => document.getElementById(id);
const SCENES = ['bathroom', 'landing', 'model'];
const LEVEL = { diy: 'Try yourself', check: 'Check, then call', urgent: 'Urgent' };

const S = {
  scene: 'bathroom', xray: 'full', iso: true, light: true, tap: false,
  flushAt: -1e9, now: 0, scenario: null, focus: null, selected: null,
};
const getState = () => S;
const esc = s => s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

// ---------- views ----------
const photos = {
  bathroom: createPhotoView($('cv-bathroom'), 'bathroom', getState),
  landing: createPhotoView($('cv-landing'), 'landing', getState),
};
let model = null, modelLoading = false;
async function loadModel() {
  if (model || modelLoading) return;
  modelLoading = true;
  try {
    const { createModel } = await import('./model3d.js');
    model = createModel($('view-model'), getState, id => select(id));
    $('model-msg').remove();
  } catch (err) {
    $('model-msg').textContent = 'The 3D model could not start in this browser. The two photo views still work.';
    console.error(err);
  }
}

// ---------- pins ----------
const pins = {};
SCENES.forEach(scene => {
  pins[scene] = COMPONENTS.filter(c => c.at[scene]).map(c => {
    const b = document.createElement('button');
    b.className = 'pin'; b.dataset.conf = c.conf; b.style.setProperty('--c', SYSTEMS[c.sys].color);
    b.innerHTML = `<i></i><span>${esc(c.name)}</span>`;
    b.setAttribute('aria-label', `${c.name}. ${CONFIDENCE[c.conf]}`);
    b.onclick = () => select(c.id);
    if (scene !== 'model') {
      const [x, y] = c.at[scene];
      b.style.left = (x / 1500 * 100) + '%'; b.style.top = (y / 2000 * 100) + '%';
      if (x > (scene === 'bathroom' ? 760 : 1020) && !c.labelRight) b.classList.add('flip');
    }
    $('pins-' + scene).appendChild(b);
    return { c, b };
  });
});
function paintPins() {
  const sc = SCENARIOS.find(s => s.id === S.scenario);
  SCENES.forEach(scene => pins[scene].forEach(({ c, b }) => {
    b.classList.toggle('sel', S.selected === c.id);
    b.classList.toggle('suspect', !!sc && sc.suspects.includes(c.id));
  }));
}

// ---------- panel ----------
$('symptoms').innerHTML = SCENARIOS.map(s =>
  `<button data-id="${s.id}" aria-pressed="false"><span class="swatch" style="--c:${SYSTEMS[s.sys].color}"></span><b>${esc(s.title)}</b><span class="chip ${s.level}">${LEVEL[s.level]}</span></button>`).join('');
$('symptoms').onclick = e => {
  const b = e.target.closest('button'); if (!b) return;
  setScenario(S.scenario === b.dataset.id ? null : b.dataset.id);
};
$('legend').innerHTML = Object.values(SYSTEMS).map(s => `<div><span class="swatch" style="--c:${s.color}"></span>${s.name}</div>`).join('');

function renderDetail() {
  const d = $('detail');
  const comp = COMPONENTS.find(c => c.id === S.selected);
  const sc = SCENARIOS.find(s => s.id === S.scenario);
  if (comp) {
    d.innerHTML = `
      <div class="meta"><span class="swatch" style="--c:${SYSTEMS[comp.sys].color}"></span><span class="chip conf">${CONFIDENCE[comp.conf]}</span></div>
      <h3>${esc(comp.name)}</h3>
      <div class="spec">${esc(comp.spec)}</div>
      <p>${esc(comp.what)}</p>
      <p><strong>When it goes wrong.</strong> ${esc(comp.fails)}</p>
      ${sc ? `<button class="linkish" id="back">Back to “${esc(sc.title)}”</button>` : ''}`;
    if (sc) $('back').onclick = () => select(null);
  } else if (sc) {
    const names = sc.suspects.map(id => COMPONENTS.find(c => c.id === id).name).join(', ');
    d.innerHTML = `
      <div class="meta"><span class="chip ${sc.level}">${LEVEL[sc.level]}</span><span class="spec">${SYSTEMS[sc.sys].name}</span></div>
      <h3>${esc(sc.title)}</h3>
      <ol>${sc.steps.map(s => `<li>${esc(s)}</li>`).join('')}</ol>
      <p class="call"><strong>Who to call.</strong> ${esc(sc.call)}</p>
      <p><strong>How soon.</strong> ${esc(sc.urgency)}</p>
      <p class="spec">Flashing on the picture: ${esc(names)}</p>`;
  } else {
    d.innerHTML = `
      <h3>Everything is working</h3>
      <p>The moving dashes are current and water as they run right now. Choose a symptom above, or tap any dot on the picture to see what that part does and how it fails.</p>`;
  }
}

function paintControls() {
  document.querySelectorAll('.tabs button').forEach(b => b.setAttribute('aria-selected', b.dataset.scene === S.scene));
  document.querySelectorAll('#xray button').forEach(b => b.setAttribute('aria-pressed', b.dataset.x === S.xray));
  document.querySelectorAll('#symptoms button').forEach(b => b.setAttribute('aria-pressed', b.dataset.id === S.scenario));
  SCENES.forEach(s => $('view-' + s).classList.toggle('on', s === S.scene));
  const set = (id, on, text) => { $(id).setAttribute('aria-pressed', on); $(id).querySelector('small').textContent = text; };
  set('t-iso', S.iso, S.iso ? 'on' : 'off');
  set('t-light', S.light, S.light ? 'on' : 'off');
  set('t-tap', S.tap, S.tap ? 'running' : 'off');
  $('hint').textContent = S.scene === 'model' ? 'Drag to orbit, scroll to zoom'
    : S.xray === 'lens' ? 'Move over the photo to look through it' : '';
}

function select(id) {
  S.selected = S.selected === id ? null : id;
  renderDetail(); paintPins();
}
function setScenario(id) {
  S.scenario = id; S.selected = null;
  const sc = SCENARIOS.find(s => s.id === id);
  S.focus = sc ? sc.sys : null;
  if (sc) {
    if (S.xray === 'off') S.xray = 'full';
    if (S.scene !== 'model' && S.scene !== sc.scene) setScene(sc.scene, true);
    if (sc.id === 'leak-below' && S.scene !== 'model') setScene('model', true);
  }
  renderDetail(); paintPins(); paintControls();
}
function setScene(scene, quiet) {
  if (!SCENES.includes(scene)) scene = 'bathroom';
  S.scene = scene;
  if (scene === 'model') loadModel();
  if (location.hash.slice(1) !== scene) history.replaceState(null, '', '#' + scene);
  if (!quiet) paintControls();
}

document.querySelector('.tabs').onclick = e => { const b = e.target.closest('button'); if (b) setScene(b.dataset.scene); };
$('xray').onclick = e => { const b = e.target.closest('button'); if (b) { S.xray = b.dataset.x; paintControls(); } };
$('t-iso').onclick = () => { S.iso = !S.iso; paintControls(); };
$('t-light').onclick = () => { S.light = !S.light; paintControls(); };
$('t-tap').onclick = () => { S.tap = !S.tap; paintControls(); };
$('t-flush').onclick = () => { S.flushAt = S.now; };
addEventListener('hashchange', () => setScene(location.hash.slice(1)));

// ---------- loop ----------
function tick(ms) {
  S.now = ms / 1000;
  if (S.scene === 'model') {
    if (model) {
      model.frame(S.now);
      pins.model.forEach(({ c, b }) => {
        const p = model.project(c.at.model);
        const off = !p || p[0] < 0.02 || p[0] > 0.98 || p[1] < 0.02 || p[1] > 0.98;
        b.classList.toggle('hide', off);
        if (!off) { b.style.left = (p[0] * 100) + '%'; b.style.top = (p[1] * 100) + '%'; b.classList.toggle('flip', p[0] > 0.7); }
      });
    }
  } else photos[S.scene].draw(S.now);
  requestAnimationFrame(tick);
}

setScene(location.hash.slice(1) || 'bathroom', true);
renderDetail(); paintPins(); paintControls();
requestAnimationFrame(tick);
