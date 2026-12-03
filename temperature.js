// Temperature: the wearer's EEG steers a language model as it writes.
//
// Three measures over the last 2 s, taken four times a second and averaged over all four
// channels (as logs):
// - alpha: 8-13 Hz as a share of 4-30 Hz power; up when attention turns inward (eyes
//   closed, relaxing, mind-wandering, associative thinking);
// - beta: 13-30 Hz as a share of 4-30 Hz power; up with engaged, effortful attention (and
//   with tension);
// - muscle: 70-110 Hz power as a share of it plus 4-30 Hz power. Above nearly all brain
//   activity and clear of 60 Hz mains, so almost purely muscle (jaw, forehead, face, neck);
//   up with clenching, frowning, talking and movement. (30-60 Hz is left out of all three:
//   at the scalp it's a mix of muscle and a little real gamma. 1-4 Hz is left out too,
//   where blinks dominate.)
// Each is expressed against its own running baseline (the last minute or so) as a level
// from 0 to 1, 0.5 being usual for this person, eased over the Follow time. The Manual
// source sets the three levels directly.
//
// The Coupling mode decides what the levels do to the model, each a different claim:
// - Calmness: calm (alpha against beta and muscle) gives a hotter temperature, for looser,
//   dreamier text.
// - Arousal: the same direction as Calmness over a wider range, so both ends reach the
//   model's failure modes: arousal (beta and muscle against alpha) cools the text, so
//   agitated or tense gives cold loops (rigid, going in circles) and drowsy or relaxed gives
//   hot noise (associations dissolving), with the liveliest text in between.
// - Two axes: alpha sets the temperature (inward drift loosens the associations), beta
//   sets how long the model remembers what it writes (focus holds the thread), and a burst
//   of muscle is a jolt that breaks the sentence and starts a new paragraph.
// In Calmness and Arousal, memory follows coherence, for a practical reason: text written in
// the coherent band of temperatures (COHERENT) is remembered, and both failure modes, the
// cold loops and the hot noise, are soon forgotten, so the text can find its way back
// from either instead of staying stuck.
//
// The model (Qwen2.5 0.5B, in temperature-worker.js) divides its scores by the current
// temperature at every token, with the whole vocabulary in play, and keeps each piece of
// text in its context for as long as the retention it was written with allows. Each word
// is tinted by the temperature it was written at.

import { Muse, EEG_CHANNELS, EEG_SAMPLE_RATE } from './muse.js';
import { EegStream } from './eeg-stream.js';
import { rangePowers } from './bands.js';

const WINDOW = 2 * EEG_SAMPLE_RATE;
const MEASURE_MS = 250;
const BASELINE_S = 60;
const SPREAD = 2; // z-scores mapped to a level of 0 or 1
const SHOWN_CHARS = 8000; // older text is dropped from the page
const JOLT_Z = 1.5; // a muscle burst this far above usual is a jolt (Two axes)
const JOLT_GAP_MS = 3000; // at most one jolt this often
const MEASURES = ['alpha', 'beta', 'muscle'];
// The band of temperatures where this model writes coherently: text written in it is fully
// remembered; outside it, memory fades over FADE, to nothing (Calmness and Arousal).
const COHERENT = [0.7, 1.0];
const FADE = 0.25;

function coherentRetention(t) {
  const [lo, hi] = COHERENT;
  return clamp01(Math.min((t - (lo - FADE)) / FADE, ((hi + FADE) - t) / FADE));
}

const $ = (id) => document.getElementById(id);
const controls = {
  connect: $('connect'),
  source: $('source'),
  follow: $('follow'),
  mode: $('mode'),
  seed: $('seed'),
  load: $('load'),
  start: $('start'),
  clear: $('clear'),
};
const manualInputs = Object.fromEntries(MEASURES.map((k) => [k, $(`manual-${k}`)]));
const clamp01 = (v) => Math.max(0, Math.min(1, v));
const ramp = (v, lo, hi) => clamp01((v - lo) / (hi - lo));

// ---- Measures: from the headband, or the manual sliders ----

const stream = new EegStream({ seconds: 8 });
const RANGES = { theta: [4, 8], alpha: [8, 13], beta: [13, 30], muscle: [70, 110] };

// A running mean and variance: quick at first, then over about a minute.
class Baseline {
  constructor() {
    this.mean = 0;
    this.variance = 0;
    this.count = 0;
  }

  // Adds a value and returns its z-score against what came before.
  z(value) {
    const w = Math.max(1 / ++this.count, 1 - Math.exp(-MEASURE_MS / 1000 / BASELINE_S));
    const d = value - this.mean;
    this.mean += w * d;
    this.variance = (1 - w) * (this.variance + w * d * d);
    return (value - this.mean) / Math.sqrt(this.variance + 1e-9);
  }
}

const measured = {};
function resetMeasures() {
  Object.assign(measured, {
    levels: { alpha: 0.5, beta: 0.5, muscle: 0.5 }, // eased, 0..1, 0.5 usual
    muscleZ: 0, // the latest muscle z-score, uneased, for jolts
    baselines: Object.fromEntries(MEASURES.map((k) => [k, new Baseline()])),
    count: 0,
    ready: false,
  });
}
resetMeasures();

function measure() {
  const channels = stream.channels;
  if (!muse || channels.some((c) => c.first === null)) return;
  const end = Math.min(...channels.map((c) => c.end));
  const first = Math.max(...channels.map((c) => c.first));
  if (end - first < WINDOW) return;
  const logs = { alpha: 0, beta: 0, muscle: 0 };
  for (const c of channels) {
    const samples = new Float64Array(WINDOW);
    for (let k = 0; k < WINDOW; k++) samples[k] = c.wide[(end - WINDOW + k) % stream.ring];
    const [theta, alpha, beta, muscle] = rangePowers(samples, EEG_SAMPLE_RATE, Object.values(RANGES));
    const brain = theta + alpha + beta + 1e-12;
    logs.alpha += Math.log(alpha / brain + 1e-6);
    logs.beta += Math.log(beta / brain + 1e-6);
    logs.muscle += Math.log(muscle / (brain + muscle) + 1e-6);
  }
  const z = Object.fromEntries(MEASURES.map((k) => [k, measured.baselines[k].z(logs[k] / channels.length)]));
  if (++measured.count < 8) return; // two seconds of measurements before trusting them
  const follow = 1 - Math.exp(-MEASURE_MS / 1000 / Number(controls.follow.value));
  for (const k of MEASURES) {
    const target = 0.5 + 0.5 * Math.max(-1, Math.min(1, z[k] / SPREAD));
    measured.levels[k] += follow * (target - measured.levels[k]);
  }
  measured.muscleZ = z.muscle;
  measured.ready = true;
  checkJolt();
}
setInterval(measure, MEASURE_MS);

function manual() {
  return controls.source.value === 'manual';
}

function levels() {
  if (manual()) return Object.fromEntries(MEASURES.map((k) => [k, Number(manualInputs[k].value)]));
  return measured.levels;
}

controls.source.addEventListener('change', () => {
  for (const el of document.querySelectorAll('.manual-control')) el.hidden = !manual();
});

// ---- Coupling modes ----
// Each gives, from the levels: where the temperature sits between Coolest (0) and Hottest
// (1); retention (0..1: how much of the context window the text written now stays in);
// the derived meters to show; and whether muscle bursts are jolts.

const MODES = {
  calm: {
    note: 'Calm (alpha against beta and muscle) heats the text: the calmer, the looser and dreamier. Only text written in the coherent band is remembered, so the text recovers from loops and from noise.',
    range: [0.5, 1.3],
    derive({ alpha, beta, muscle }) {
      const calm = clamp01(0.5 + (alpha - (beta + muscle) / 2));
      return { heat: calm, retention: 'coherent', meters: [['Calmness', calm]] };
    },
  },
  arousal: {
    note: 'Like Calmness, over a wider range: arousal (beta and muscle against alpha) cools the text, so agitated gives cold loops and drowsy hot noise, the liveliest text in between. Only text written in the coherent band is remembered.',
    range: [0.2, 1.7],
    // The scale's ends name the states that take the text there.
    ends: ['stimulated', 'sedated'],
    derive({ alpha, beta, muscle }) {
      const arousal = clamp01(0.5 + ((beta + muscle) / 2 - alpha));
      return { heat: 1 - arousal, retention: 'coherent', meters: [['Arousal', arousal]] };
    },
  },
  axes: {
    note: 'Alpha (inward drift) loosens the associations; beta (focus) holds the thread longer; a burst of muscle is a jolt that breaks the sentence.',
    range: [0.5, 1.3],
    jolts: true,
    derive({ alpha, beta }) {
      return { heat: alpha, retention: ramp(beta, 0.2, 0.8), meters: [['Drift', alpha], ['Focus', beta]] };
    },
  },
};

function mode() {
  return MODES[controls.mode.value];
}

function coupling() {
  return mode().derive(levels());
}

// The temperature range, set by each mode and by dragging the scale's ends.
const range = { cool: 0.5, hot: 1.3 };

function temperature() {
  return range.cool + (range.hot - range.cool) * coupling().heat;
}

function showMode() {
  const m = mode();
  $('mode-note').textContent = m.note;
  const [coolName, hotName] = m.ends ?? ['cool', 'hot'];
  document.querySelector('#cool-end .name').textContent = coolName;
  document.querySelector('#hot-end .name').textContent = hotName;
  [range.cool, range.hot] = m.range;
  showRange();
}
controls.mode.addEventListener('change', showMode);

// Dragging an end sideways moves its value (0.5 per 100 px); arrow keys step by 0.05. The
// ends keep at least 0.05 apart.
const RANGE_LIMITS = { cool: [0.05, 2.5], hot: [0.1, 3] };
const ends = { cool: $('cool-end'), hot: $('hot-end') };

function setEnd(key, value) {
  const [lo, hi] = RANGE_LIMITS[key];
  const bound = key === 'cool' ? [lo, Math.min(hi, range.hot - 0.05)] : [Math.max(lo, range.cool + 0.05), hi];
  range[key] = Math.round(Math.max(bound[0], Math.min(bound[1], value)) * 100) / 100;
  showRange();
}

function showRange() {
  for (const key of ['cool', 'hot']) {
    $(`${key}-value`).value = range[key].toFixed(2);
    ends[key].setAttribute('aria-valuenow', range[key].toFixed(2));
  }
}

for (const [key, el] of Object.entries(ends)) {
  let drag = null;
  el.addEventListener('pointerdown', (e) => {
    drag = { x: e.clientX, value: range[key] };
    el.setPointerCapture(e.pointerId);
    el.focus();
  });
  el.addEventListener('pointermove', (e) => {
    if (drag) setEnd(key, drag.value + (e.clientX - drag.x) * 0.005);
  });
  for (const type of ['pointerup', 'pointercancel']) el.addEventListener(type, () => (drag = null));
  el.addEventListener('keydown', (e) => {
    const step = { ArrowRight: 0.05, ArrowUp: 0.05, ArrowLeft: -0.05, ArrowDown: -0.05 }[e.key];
    if (!step) return;
    e.preventDefault();
    setEnd(key, range[key] + step);
  });
}
showMode();

// Jolts (Two axes): a muscle burst well above usual, at most one every few seconds. On the
// Manual source, pushing the Muscle slider high.
let lastJolt = 0;
let joltArmed = true;
function checkJolt() {
  if (!mode().jolts) return;
  const high = manual() ? Number(manualInputs.muscle.value) >= 0.85 : measured.muscleZ >= JOLT_Z;
  if (!high) {
    joltArmed = true;
    return;
  }
  const now = performance.now();
  if (!joltArmed || now - lastJolt < JOLT_GAP_MS) return;
  joltArmed = false;
  lastJolt = now;
  jolt();
}
manualInputs.muscle.addEventListener('input', checkJolt);

// ---- Readouts ----

function setMeter(id, value, text) {
  $(`${id}-bar`).style.width = value === null ? '0' : `${Math.round(Math.max(0, Math.min(1, value)) * 100)}%`;
  $(id).value = value === null ? '–' : text;
}

function tint(t) {
  // Cool white at the cool end, through amber, to red at the hot end.
  const { cool, hot } = range;
  const f = Math.max(0, Math.min(1, (t - cool) / (hot - cool || 1)));
  const stops = [[223, 233, 255], [255, 179, 107], [255, 107, 74]];
  const [a, b, u] = f < 0.5 ? [stops[0], stops[1], f * 2] : [stops[1], stops[2], (f - 0.5) * 2];
  return `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * u)).join(',')})`;
}

// The four electrodes over the last few seconds, one short strip each, newest at the
// right, on a fixed scale as on a clinical EEG (high-passed and notched, the same signal
// the band powers use).
const TRACE_S = 4;
const TRACE_UV = 50; // µV from a strip's middle to its edge
const traces = $('traces');
const tracesCtx = traces.getContext('2d');
new ResizeObserver(() => {
  const dpr = window.devicePixelRatio || 1;
  traces.width = traces.clientWidth * dpr;
  traces.height = traces.clientHeight * dpr;
  tracesCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
}).observe(traces);

function drawTraces() {
  const w = traces.clientWidth;
  const h = traces.clientHeight;
  tracesCtx.clearRect(0, 0, w, h);
  const rows = EEG_CHANNELS.length;
  const row = h / rows;
  const label = 34; // room for the channel names
  tracesCtx.font = '10px system-ui, sans-serif';
  tracesCtx.textBaseline = 'middle';
  const channels = stream.channels;
  const end = Math.min(...channels.map((c) => c.end));
  const span = TRACE_S * EEG_SAMPLE_RATE;
  EEG_CHANNELS.forEach((name, k) => {
    const mid = row * (k + 0.5);
    tracesCtx.fillStyle = '#666';
    tracesCtx.fillText(name, 0, mid);
    tracesCtx.strokeStyle = '#1e1e1e';
    tracesCtx.lineWidth = 1;
    tracesCtx.beginPath();
    tracesCtx.moveTo(label, mid);
    tracesCtx.lineTo(w, mid);
    tracesCtx.stroke();
    const c = channels[k];
    if (!muse || c.first === null) return;
    const from = Math.max(c.first, end - span);
    const step = Math.max(1, Math.floor(span / (w - label))); // about a sample per pixel
    tracesCtx.strokeStyle = '#ddd';
    tracesCtx.beginPath();
    for (let i = from; i < end; i += step) {
      const x = label + ((i - (end - span)) / span) * (w - label);
      const v = Math.max(-1, Math.min(1, c.wide[i % stream.ring] / TRACE_UV));
      const y = mid - v * (row / 2 - 1);
      if (i === from) tracesCtx.moveTo(x, y);
      else tracesCtx.lineTo(x, y);
    }
    tracesCtx.stroke();
  });
}

function frame() {
  drawTraces();
  const live = manual() || measured.ready;
  const level = levels();
  for (const k of MEASURES) setMeter(k, live ? level[k] : null, `${Math.round(level[k] * 100)}%`);
  const { meters } = coupling();
  ['a', 'b'].forEach((slot, i) => {
    const meter = meters[i];
    $(`derived-${slot}-row`).hidden = !meter;
    if (!meter) return;
    $(`derived-${slot}-label`).textContent = meter[0];
    setMeter(`derived-${slot}`, live ? meter[1] : null, `${Math.round(meter[1] * 100)}%`);
  });
  const t = temperature();
  const { cool, hot } = range;
  $('needle').style.left = `${(100 * (t - cool)) / (hot - cool || 1)}%`;
  // The faint needle: where the words being spoken were written (with a voice on).
  const spoken = $('spoken-needle');
  spoken.hidden = !speech.ctx || speech.spokenT === null;
  if (!spoken.hidden) spoken.style.left = `${100 * clamp01((speech.spokenT - cool) / (hot - cool || 1))}%`;
  $('temperature').value = t.toFixed(2);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

// ---- The model, in a worker (temperature-worker.js) ----

const textBox = $('text');
const status = (message) => ($('status').textContent = message);
const worker = new Worker(new URL('./temperature-worker.js', import.meta.url), { type: 'module' });
let ready = false;
let writing = false;
let written = false; // whether the model has written anything since the seed

// The worker reads the temperature as it writes, how long to remember what it writes, and
// a count of jolts; keep them current. Where the page is cross-origin isolated (serve.py
// sends the headers), they're shared memory the worker reads at every token; otherwise
// messages, which it can only take up between bursts of writing.
const shared = self.crossOriginIsolated ? new Float32Array(new SharedArrayBuffer(16)) : null;
if (shared) worker.postMessage({ type: 'shared', buffer: shared.buffer });
function jolt() {
  if (shared) shared[2] += 1;
  else worker.postMessage({ type: 'jolt' });
}
setInterval(() => {
  const value = temperature();
  const { retention } = coupling();
  const keep = retention === 'coherent' ? coherentRetention(value) : retention;
  if (shared) {
    shared[0] = value;
    shared[1] = keep;
  } else {
    worker.postMessage({ type: 'temperature', value, retention: keep });
  }
}, 50);
const sendScript = () => worker.postMessage({ type: 'latinOnly', value: $('script').value === 'latin' });
$('script').addEventListener('change', sendScript);
sendScript();

function showSeed() {
  textBox.textContent = '';
  const seed = document.createElement('span');
  seed.className = 'seed';
  seed.textContent = controls.seed.value;
  textBox.append(seed);
}
showSeed();
controls.seed.addEventListener('input', () => {
  if (!written) showSeed();
});

// Every word gets its own colour, from the temperature it was written at, so the colour
// shifts smoothly along the text as the temperature eases.
function append(text, t) {
  if (!text) return;
  written = true;
  const span = document.createElement('span');
  span.style.color = tint(t);
  span.title = `temperature ${t.toFixed(2)}`;
  span.textContent = text;
  textBox.append(span);
  while (textBox.textContent.length > SHOWN_CHARS && textBox.firstElementChild) textBox.firstElementChild.remove();
  textBox.scrollTop = textBox.scrollHeight;
}

worker.onmessage = ({ data }) => {
  if (data.type === 'progress') controls.load.textContent = `Loading… ${data.percent}%`;
  else if (data.type === 'ready') {
    ready = true;
    controls.load.textContent = 'Model loaded';
    controls.start.disabled = false;
    status(`Ready: ${data.model}, on this computer.`);
  } else if (data.type === 'text') {
    written = true;
    if (speaking()) speak(data.text, data.temperature);
    else append(data.text, data.temperature);
  }
  else if (data.type === 'rate') status(`${data.tokensPerSecond.toFixed(1)} tokens/s`);
  else if (data.type === 'stopped') {
    writing = false;
    if (speaking()) cut(true); // speak what's left
    controls.start.textContent = 'Write';
  } else if (data.type === 'error') {
    console.error(data.message);
    status(`Problem: ${data.message}`);
    if (!ready) {
      controls.load.disabled = false;
      controls.load.textContent = 'Load model';
    }
  }
};

controls.load.addEventListener('click', () => {
  controls.load.disabled = true;
  controls.load.textContent = 'Loading…';
  status('Loading the model…');
  worker.postMessage({ type: 'load' });
});

controls.start.addEventListener('click', () => {
  if (!ready) return;
  if (writing) {
    worker.postMessage({ type: 'stop' });
    controls.start.textContent = 'Stopping…';
  } else {
    writing = true;
    controls.start.textContent = 'Stop';
    worker.postMessage({ type: 'write', seed: controls.seed.value });
  }
});

controls.clear.addEventListener('click', () => {
  worker.postMessage({ type: 'clear' });
  silence(false);
  written = false;
  showSeed();
});

// ---- Speech (Kokoro, in temperature-speech-worker.js) ----
// With a voice chosen, the model's text is held back and spoken a phrase at a time: a
// sentence (or a line), or a clause once there's enough of one, or failing that a long
// stretch cut at a space. Each phrase goes to Kokoro in turn, and its pieces appear as its
// audio plays, spread over its length by their share of its characters. The model waits
// (between bursts) while more than a sentence or so is still to be spoken, so what's heard
// isn't far behind the temperature it was written at.

const HOLD_CHARS = 160; // hold the model while this much text is waiting to be spoken...
const RESUME_CHARS = 80; // ...and let it go on once it's down to this
const CLAUSE_CHARS = 60; // a clause long enough to be spoken on its own
const LONGEST_CHARS = 160; // a phrase with no break at all is cut at a space after this

const voiceSelect = $('voice');
const speech = {
  worker: null,
  ready: false,
  ctx: null,
  buffer: [], // pieces from the model not yet in a phrase: { text, t }
  phrases: [], // phrases not yet finished playing, in order
  nextId: 0,
  playUntil: 0, // when the last scheduled phrase ends (audio clock)
  held: false,
  timers: new Set(),
  spokenT: null, // the temperature the words being spoken were written at
};

function speaking() {
  return Boolean(voiceSelect.value) && speech.ready;
}

function speak(text, t) {
  speech.buffer.push({ text, t });
  cut(false);
}

// Where the first phrase in the text ends, or -1 if there isn't a whole one yet.
function phraseEnd(text) {
  const sentence = /[.!?\u2026]["'\u201D\u2019)\]]*\s|\n/.exec(text);
  if (sentence) return sentence.index + sentence[0].length;
  const clause = [...text.matchAll(/[,;:\u2014\u2013]\s/g)].at(-1);
  if (clause && clause.index >= CLAUSE_CHARS) return clause.index + clause[0].length;
  if (text.length >= LONGEST_CHARS) {
    const space = text.lastIndexOf(' ');
    return space > 0 ? space + 1 : text.length;
  }
  return -1;
}

// Takes whole phrases off the front of the buffer (all of it, if final) and queues them.
function cut(final) {
  for (;;) {
    const text = speech.buffer.map((p) => p.text).join('');
    let end = phraseEnd(text);
    if (end < 0 && final && text) end = text.length;
    if (end < 0) return;
    const pieces = [];
    let n = 0;
    while (n < end) {
      const piece = speech.buffer[0];
      if (n + piece.text.length <= end) {
        pieces.push(speech.buffer.shift());
        n += piece.text.length;
      } else {
        pieces.push({ text: piece.text.slice(0, end - n), t: piece.t });
        piece.text = piece.text.slice(end - n);
        n = end;
      }
    }
    queuePhrase(pieces);
  }
}

function queuePhrase(pieces) {
  const text = pieces.map((p) => p.text).join('');
  const phrase = { id: speech.nextId++, pieces, chars: text.length, audio: undefined, start: null, end: null };
  speech.phrases.push(phrase);
  const said = text.replace(/\s+/g, ' ').trim();
  if (/[\p{L}\p{N}]/u.test(said)) speech.worker.postMessage({ type: 'say', id: phrase.id, text: said, voice: voiceSelect.value });
  else phrase.audio = null; // nothing to say (a line break, a dash): just show it in turn
  play();
}

function later(at, fn) {
  const id = setTimeout(() => {
    speech.timers.delete(id);
    fn();
  }, Math.max(0, (at - speech.ctx.currentTime) * 1000));
  speech.timers.add(id);
}

// Schedules every phrase whose audio is in, in order, back to back, with its pieces'
// appearances.
function play() {
  const ctx = speech.ctx;
  for (const phrase of speech.phrases) {
    if (phrase.start !== null) continue;
    if (phrase.audio === undefined) return; // still being spoken by Kokoro
    const start = Math.max(ctx.currentTime + 0.05, speech.playUntil);
    let duration = 0;
    if (phrase.audio) {
      const { samples, rate } = phrase.audio;
      const buffer = ctx.createBuffer(1, samples.length, rate);
      buffer.copyToChannel(samples, 0);
      const source = ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(ctx.destination);
      source.start(start);
      phrase.source = source;
      duration = buffer.duration;
    }
    phrase.start = start;
    phrase.end = start + duration;
    speech.playUntil = phrase.end;
    let before = 0;
    for (const piece of phrase.pieces) {
      later(start + (duration * before) / phrase.chars, () => {
        piece.shown = true;
        speech.spokenT = piece.t;
        append(piece.text, piece.t);
      });
      before += piece.text.length;
    }
  }
}

// Stops the voice and drops what's waiting; with reveal, shows the unspoken text at once.
function silence(reveal) {
  for (const id of speech.timers) clearTimeout(id);
  speech.timers.clear();
  for (const phrase of speech.phrases) {
    phrase.source?.stop();
    if (reveal) for (const piece of phrase.pieces) if (!piece.shown) append(piece.text, piece.t);
  }
  if (reveal) for (const piece of speech.buffer) append(piece.text, piece.t);
  speech.phrases = [];
  speech.buffer = [];
  speech.playUntil = 0;
  speech.spokenT = null;
  speech.worker?.postMessage({ type: 'clear' });
}

// Holds the model while too much is waiting to be spoken: whole phrases not yet started,
// and what's left of the one playing. The unfinished phrase in the buffer doesn't count:
// it can't be spoken until the model finishes it, so holding for it would stall everything.
setInterval(() => {
  const now = speech.ctx?.currentTime ?? 0;
  speech.phrases = speech.phrases.filter((p) => p.end === null || p.end > now);
  const waiting = speech.phrases.reduce((n, p) => {
    if (p.start === null || p.start >= now) return n + p.chars;
    return n + (p.chars * (p.end - now)) / (p.end - p.start || 1);
  }, 0);
  const hold = speaking() && waiting > (speech.held ? RESUME_CHARS : HOLD_CHARS);
  if (hold !== speech.held) {
    speech.held = hold;
    worker.postMessage({ type: 'hold', value: hold });
  }
}, 200);

voiceSelect.addEventListener('change', () => {
  if (!voiceSelect.value) {
    silence(true);
    return;
  }
  // Created on this click: browsers only let a page start sound after a gesture.
  speech.ctx ??= new AudioContext();
  speech.ctx.resume();
  if (speech.worker) return;
  speech.worker = new Worker(new URL('./temperature-speech-worker.js', import.meta.url), { type: 'module' });
  speech.worker.onmessage = ({ data }) => {
    if (data.type === 'progress') status(`Loading the voice… ${data.percent}%`);
    else if (data.type === 'ready') {
      speech.ready = true;
      status(`Voice ready: Kokoro, on the ${data.device === 'webgpu' ? 'GPU' : 'CPU'}.`);
    } else if (data.type === 'audio') {
      const phrase = speech.phrases.find((p) => p.id === data.id);
      if (!phrase) return;
      phrase.audio = data.samples ? { samples: data.samples, rate: data.rate } : null;
      play();
    } else if (data.type === 'error') {
      console.error(data.message);
      status(`Voice problem: ${data.message}`);
    }
  };
  status('Loading the voice…');
  speech.worker.postMessage({ type: 'load' });
});

// ---- Panel ----

const PANEL_KEY = 'temperature.panelCollapsed';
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
  stream.reset();
  resetMeasures();
  const current = new Muse();
  muse = current;
  muse.onEeg = (ch, seq, samples) => stream.add(ch, seq, samples);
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
