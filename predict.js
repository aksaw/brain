// Predict: a machine finishing your thoughts. A small model learns, live, to predict the
// whole head's EEG a moment ahead, and its prediction is drawn running ahead of the real
// trace, in 3D on the signal's principal axes. Where the prediction holds, you're
// predictable; where it breaks, something new happened. The surprise is also heard.
//
// The model is a vector autoregressive predictor fitted by recursive least squares
// (forecast.js) on the smoothed four channels at 64 Hz. Each step it also forecasts 125 ms
// ahead; when that moment arrives the forecast is scored against what happened: its error
// as a share of the signal's usual spread, capped at 1 (no better than guessing the
// average). Predictable is 1 minus that share, averaged over the last few seconds, so a
// burst of the unforeseen counts as a stretch of zero rather than swamping the rest;
// Surprise is the square root of the share, following within a tenth of a second.

import { Muse, EEG_CHANNELS, EEG_SAMPLE_RATE } from './muse.js';
import { EegStream } from './eeg-stream.js';
import { PrincipalAxes } from './pca.js';
import { VarPredictor } from './forecast.js';

const DECIMATE = 4;
const RATE = EEG_SAMPLE_RATE / DECIMATE; // the model's sample rate, 64 Hz
const ORDER = 12; // samples of history per prediction (about 190 ms)
const UNIT = 30; // µV per model unit, to keep the model's numbers near 1
const SCORE_STEPS = 8; // the scored forecast looks 125 ms ahead
const MAX_STEPS = RATE; // forecasts are made 1 s long; Horizon picks how much is drawn
const SCORE_S = 3; // Predictable averages over about this long
const SURPRISE_S = 0.1; // Surprise follows this quickly
const SPIN_S = 30; // seconds per turn when rotating
const CAMERA = 3.2;
const FIT = 0.62;

const $ = (id) => document.getElementById(id);
const controls = {
  connect: $('connect'),
  horizon: $('horizon'),
  memory: $('memory'),
  scale: $('scale'),
  trail: $('trail'),
  ghost: $('ghost'),
  spin: $('spin'),
  sound: $('sound'),
  volume: $('volume'),
};

const stream = new EegStream({ seconds: 16 });
const axes = new PrincipalAxes(EEG_CHANNELS.length, { rate: RATE });
const predictor = new VarPredictor(EEG_CHANNELS.length, { order: ORDER, memory: memorySamples() });
const state = {};

function memorySamples() {
  return Number(controls.memory.value) * RATE;
}

function reset() {
  stream.reset();
  axes.reset();
  predictor.reset();
  Object.assign(state, {
    next: null, // the next raw sample index to take
    step: null, // the newest model step (raw index / DECIMATE)
    snapshots: new Map(), // model step -> the forecast made then
    pending: [], // scored forecasts waiting for their moment: { target, value }
    mean: null,
    variance: 0,
    error: 1, // average error share (starts at "knows nothing")
    shortError: 0,
    scored: 0,
  });
}
reset();
controls.memory.addEventListener('change', () => predictor.setMemory(memorySamples()));

// Takes every fourth sample that all four channels have, learns from it, scores the
// forecast made for this moment, and makes new forecasts.
function advance() {
  const channels = stream.channels;
  if (channels.some((c) => c.first === null)) return;
  const end = Math.min(...channels.map((c) => c.end));
  const first = Math.max(...channels.map((c) => c.first), end - stream.ring + 1);
  if (state.next === null || state.next < first) state.next = Math.ceil(first / DECIMATE) * DECIMATE;
  const slow = 1 - Math.exp(-1 / (SCORE_S * RATE));
  const quick = 1 - Math.exp(-1 / (SURPRISE_S * RATE));
  for (; state.next < end; state.next += DECIMATE) {
    const i = state.next;
    const step = i / DECIMATE;
    const v = channels.map((c) => c.values[i % stream.ring] / UNIT);

    // How far this moment is from the signal's usual place, as the yardstick for errors.
    state.mean ??= v.slice();
    let spread = 0;
    for (let c = 0; c < v.length; c++) {
      state.mean[c] += 0.2 * slow * (v[c] - state.mean[c]);
      spread += (v[c] - state.mean[c]) ** 2;
    }
    state.variance += slow * (spread - state.variance);

    while (state.pending.length && state.pending[0].target <= step) {
      const { target, value } = state.pending.shift();
      if (target !== step) continue;
      let error = 0;
      for (let c = 0; c < v.length; c++) error += (v[c] - value[c]) ** 2;
      const share = state.variance > 0 ? Math.min(1, error / state.variance) : 1;
      state.error += slow * (share - state.error);
      state.shortError += quick * (share - state.shortError);
      state.scored++;
    }

    axes.add(v);
    predictor.add(v);
    const forecast = predictor.forecast(MAX_STEPS);
    if (forecast) {
      state.snapshots.set(step, forecast);
      state.snapshots.delete(step - 2 * MAX_STEPS);
      state.pending.push({ target: step + SCORE_STEPS, value: forecast[SCORE_STEPS - 1] });
    }
    state.step = step;
  }
}

function scores() {
  if (state.scored < RATE || state.variance <= 0) return null;
  return {
    predictable: Math.max(0, Math.min(1, 1 - state.error)),
    surprise: Math.sqrt(Math.max(0, state.shortError)),
  };
}

// ---- Drawing ----

const canvas = $('plot');
const ctx = canvas.getContext('2d');
new ResizeObserver(() => {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * dpr;
  canvas.height = canvas.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}).observe(canvas);

// Rotation: a slow turn (when Rotate is on) plus whatever the mouse adds.
const dragged = { yaw: 0, pitch: 0.35 };
let drag = null;
const stage = $('stage');
stage.addEventListener('pointerdown', (e) => {
  drag = { x: e.clientX, y: e.clientY };
  stage.setPointerCapture(e.pointerId);
});
stage.addEventListener('pointermove', (e) => {
  if (!drag) return;
  dragged.yaw += (e.clientX - drag.x) * 0.01;
  dragged.pitch = Math.max(-1.5, Math.min(1.5, dragged.pitch + (e.clientY - drag.y) * 0.01));
  drag = { x: e.clientX, y: e.clientY };
});
for (const type of ['pointerup', 'pointercancel']) stage.addEventListener(type, () => (drag = null));

function projector(now) {
  const yaw = dragged.yaw + (controls.spin.checked ? (2 * Math.PI * now) / 1000 / SPIN_S : 0);
  const [ca, sa, ct, st] = [Math.cos(yaw), Math.sin(yaw), Math.cos(dragged.pitch), Math.sin(dragged.pitch)];
  const size = Math.min(canvas.clientWidth, canvas.clientHeight);
  const radius = size / 2 - 16;
  const cx = canvas.clientWidth / 2;
  const cy = canvas.clientHeight / 2;
  return ([x, y, z]) => {
    const x1 = x * ca + z * sa;
    const z1 = -x * sa + z * ca;
    const y2 = y * ct - z1 * st;
    const z2 = y * st + z1 * ct;
    const s = (FIT * CAMERA) / (CAMERA - z2);
    return [cx + x1 * s * radius, cy - y2 * s * radius, 0.35 + 0.65 * Math.max(0, Math.min(1, (z2 + 1.7) / 3.4))];
  };
}

// A model-unit vector to plot coordinates: onto the principal axes, scaled so the Scale
// setting's µV reach the edge, each axis clamped there.
function toPlot(v, scale) {
  return axes.project(v).map((p) => Math.max(-1, Math.min(1, (p * UNIT) / scale)));
}

// Draws a path through projected points, fading from `from` to `to` opacity along it.
function path(points, colour, width, from, to) {
  if (points.length < 2) return;
  ctx.strokeStyle = colour;
  ctx.lineWidth = width;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  const pieces = Math.min(24, points.length - 1);
  const per = (points.length - 1) / pieces;
  for (let k = 0; k < pieces; k++) {
    const a = Math.floor(k * per);
    const b = Math.min(points.length - 1, Math.ceil((k + 1) * per));
    const t = (k + 0.5) / pieces;
    ctx.globalAlpha = (from + (to - from) * t) * points[a][2];
    ctx.beginPath();
    ctx.moveTo(points[a][0], points[a][1]);
    for (let i = a + 1; i <= b; i++) ctx.lineTo(points[i][0], points[i][1]);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

function draw() {
  const now = performance.now();
  ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
  const shown = axes.update(now);
  const score = scores();
  updateReadouts(score);
  sound.update(score);
  $('ghost-legend').hidden = !controls.ghost.checked;

  if (!shown || state.step === null) {
    ctx.fillStyle = '#666';
    ctx.font = '14px system-ui, sans-serif';
    ctx.textAlign = 'center';
    const message = muse ? 'Learning your signal…' : 'Connect the headband to begin.';
    ctx.fillText(message, canvas.clientWidth / 2, canvas.clientHeight / 2);
    requestAnimationFrame(draw);
    return;
  }

  const project = projector(now);
  const scale = Number(controls.scale.value);
  const horizon = Math.round(Number(controls.horizon.value) * RATE);
  const newest = state.step * DECIMATE;
  const trail = Math.round(Number(controls.trail.value) * EEG_SAMPLE_RATE);
  const ring = stream.ring;
  const sample = (i) => stream.channels.map((c) => c.values[i % ring] / UNIT);

  // You: the real trace, at the full rate, up to the newest step the model has seen.
  const real = [];
  const start = Math.max(newest - trail, Math.max(...stream.channels.map((c) => c.first)));
  for (let i = start; i <= newest; i++) real.push(project(toPlot(sample(i), scale)));
  path(real, '#fff', 1.5, 0.08, 1);

  // What it predicted a moment ago for the stretch that has just happened, laid over it.
  if (controls.ghost.checked) {
    const old = state.snapshots.get(state.step - horizon);
    if (old) {
      const ghost = [project(toPlot(sample(newest - horizon * DECIMATE), scale))];
      for (let k = 0; k < horizon; k++) ghost.push(project(toPlot(old[k], scale)));
      path(ghost, '#ffb36b', 1.25, 0.15, 0.7);
    }
  }

  // The prediction, running on from now: brighter when it has been reliable.
  const forecast = state.snapshots.get(state.step);
  const confidence = score ? 0.3 + 0.7 * score.predictable : 0.3;
  if (forecast) {
    const ahead = [real[real.length - 1]];
    for (let k = 0; k < horizon; k++) ahead.push(project(toPlot(forecast[k], scale)));
    path(ahead, '#7fc8ff', 2, confidence, 0.05);
  }

  // The newest point, swelling with surprise.
  const [hx, hy, hb] = real[real.length - 1];
  const surprise = score ? score.surprise : 0;
  ctx.fillStyle = '#fff';
  ctx.shadowColor = '#fff';
  ctx.shadowBlur = 24 * surprise;
  ctx.globalAlpha = hb;
  ctx.beginPath();
  ctx.arc(hx, hy, 3 + 9 * surprise * surprise, 0, 2 * Math.PI);
  ctx.fill();
  ctx.shadowBlur = 0;
  ctx.globalAlpha = 1;

  requestAnimationFrame(draw);
}

function updateReadouts(score) {
  const set = (id, value) => {
    $(`${id}-bar`).style.width = value === null ? '0' : `${Math.round(value * 100)}%`;
    $(id).value = value === null ? '–' : `${Math.round(value * 100)}%`;
  };
  set('predictable', score ? score.predictable : null);
  set('surprise', score ? score.surprise : null);
}

// ---- Sound: a low, dark hum while predictable, opening up bright and noisy with surprise ----

const sound = {
  audio: null,
  start() {
    const context = new AudioContext();
    const master = context.createGain();
    master.gain.value = 0;
    master.connect(context.destination);
    const filter = context.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.value = 150;
    filter.Q.value = 3;
    filter.connect(master);
    for (const [freq, type, level] of [[55, 'sawtooth', 0.35], [55 * 1.006, 'sawtooth', 0.35], [110, 'sine', 0.25]]) {
      const osc = context.createOscillator();
      osc.type = type;
      osc.frequency.value = freq;
      const g = context.createGain();
      g.gain.value = level;
      osc.connect(g).connect(filter);
      osc.start();
    }
    // Breath of noise, let in by surprise.
    const noise = context.createBufferSource();
    const buffer = context.createBuffer(1, 2 * context.sampleRate, context.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;
    noise.buffer = buffer;
    noise.loop = true;
    const band = context.createBiquadFilter();
    band.type = 'bandpass';
    band.frequency.value = 2500;
    band.Q.value = 0.7;
    const noiseGain = context.createGain();
    noiseGain.gain.value = 0;
    noise.connect(band).connect(noiseGain).connect(master);
    noise.start();
    this.audio = { context, master, filter, noiseGain };
  },
  update(score) {
    if (!this.audio) return;
    const { context, master, filter, noiseGain } = this.audio;
    const t = context.currentTime;
    const surprise = score ? score.surprise : 0;
    const on = controls.sound.checked && score;
    master.gain.setTargetAtTime(on ? Number(controls.volume.value) ** 2 * 0.5 : 0, t, 0.1);
    filter.frequency.setTargetAtTime(150 * 2 ** (4.5 * surprise), t, 0.05);
    noiseGain.gain.setTargetAtTime(0.25 * surprise * surprise, t, 0.05);
  },
};

controls.sound.addEventListener('change', () => {
  // Audio may only start from a user action, such as ticking the box.
  if (controls.sound.checked && !sound.audio) sound.start();
  if (sound.audio) controls.sound.checked ? sound.audio.context.resume() : sound.audio.context.suspend();
});

// ---- Panel ----

const PANEL_KEY = 'predict.panelCollapsed';
const panelToggle = $('panel-toggle');
function setPanelCollapsed(collapsed) {
  document.body.classList.toggle('collapsed', collapsed);
  panelToggle.textContent = collapsed ? '☰' : '›';
  panelToggle.title = collapsed ? 'Show settings' : 'Hide settings';
  panelToggle.setAttribute('aria-label', panelToggle.title);
  panelToggle.setAttribute('aria-expanded', String(!collapsed));
  try {
    localStorage.setItem(PANEL_KEY, collapsed ? '1' : '0');
  } catch {
    // Storage unavailable: just don't remember.
  }
}
panelToggle.addEventListener('click', () => setPanelCollapsed(!document.body.classList.contains('collapsed')));
try {
  setPanelCollapsed(localStorage.getItem(PANEL_KEY) === '1');
} catch {
  setPanelCollapsed(false);
}

// ---- Headband ----

let muse = null;
if (!navigator.bluetooth) {
  $('unsupported').hidden = false;
  controls.connect.disabled = true;
}

function setButton(label, busy = false) {
  controls.connect.textContent = label;
  controls.connect.disabled = busy;
}

controls.connect.addEventListener('click', async () => {
  if (muse) {
    setButton('Disconnecting…', true);
    const closing = muse;
    await closing.disconnect();
    if (muse === closing && !closing.device?.gatt.connected) closing.onDisconnect();
    return;
  }
  reset();
  const current = new Muse();
  muse = current;
  muse.onEeg = (ch, seq, samples) => {
    stream.add(ch, seq, samples);
    advance();
  };
  muse.onDisconnect = () => {
    if (muse !== current) return;
    muse = null;
    setButton('Connect');
  };
  try {
    setButton('Connecting…', true);
    await muse.connect();
    setButton('Disconnect');
  } catch (err) {
    console.error(err);
    muse = null;
    setButton('Connect');
  }
});

requestAnimationFrame(draw);
