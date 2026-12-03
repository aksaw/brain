// Surprise: organic against artificial surprise, word by word. A design prototype.
//
// A passage is shown one word at a time at a fixed point (so the eyes stay still). The
// language model scores every word's surprisal beforehand (surprise-worker.js); the brain's
// surprise is the N400, a negative swing about 0.3–0.5 s after a word that is larger the
// less expected the word (Kutas & Hillyard 1980), and whose size tracks a language model's
// surprisal (Frank et al. 2015). Here it's measured crudely: the four channels averaged,
// the mean from 300 to 500 ms against the 100 ms before the word, with blinks (over
// 120 µV peak to peak) left out. The Muse's electrodes are far from where the N400 is
// strongest, and single words are noisy, so this is about what the comparison would look
// like rather than a measurement. The Simulated source makes up a response from the
// model's surprisal plus noise, to preview the page without the headband.

import { Muse, EEG_SAMPLE_RATE } from './muse.js';
import { EegStream } from './eeg-stream.js';

const WORD_MS = 350; // each word is shown this long, then a blank until the next
const BEFORE_MS = 100;
const AFTER_MS = 800;
const N400_MS = [300, 500];
const REJECT_UV = 120;
const BITS_FULL = 20; // the model's mark is full width at this many bits

const $ = (id) => document.getElementById(id);
const rsvp = $('rsvp');
const passage = $('passage');
const status = (text) => ($('status').textContent = text);

// ---- The model ----

const worker = new Worker(new URL('./surprise-worker.js', import.meta.url), { type: 'module' });
let scored = null; // [{ word, bits }]
worker.onmessage = ({ data }) => {
  if (data.type === 'ready') {
    status('Scoring the passage…');
    worker.postMessage({ type: 'score', text: $('text').value });
  } else if (data.type === 'scores') {
    scored = data.words;
    $('load').textContent = 'Rescore';
    $('load').disabled = false;
    $('read').disabled = false;
    status(`Scored ${scored.length} words. Read when ready; keep your eyes on the word.`);
  } else if (data.type === 'error') {
    status(`Problem: ${data.message}`);
    $('load').disabled = false;
  }
};
let loaded = false;
$('load').addEventListener('click', () => {
  $('load').disabled = true;
  status(loaded ? 'Scoring the passage…' : 'Loading the model…');
  worker.postMessage(loaded ? { type: 'score', text: $('text').value } : { type: 'load' });
  loaded = true;
});

// ---- The brain ----

const stream = new EegStream({ seconds: 16 });
let muse = null;
let clock = null; // { end, at }: the newest sample index and when it arrived

// The sample index at time t (performance.now()), from when the newest samples arrived.
function sampleAt(t) {
  return clock.end - ((clock.at - t) * EEG_SAMPLE_RATE) / 1000;
}

const SAMPLES = Math.round(((BEFORE_MS + AFTER_MS) * EEG_SAMPLE_RATE) / 1000);
const msAt = (k) => (k * 1000) / EEG_SAMPLE_RATE - BEFORE_MS;

// The epoch around a word shown at time t: the four channels averaged, against the 100 ms
// before. Null if there's no data, or if it holds a blink.
function epochFromHeadband(t) {
  if (!clock) return null;
  const start = Math.round(sampleAt(t - BEFORE_MS));
  const epoch = new Float32Array(SAMPLES);
  for (let k = 0; k < SAMPLES; k++) {
    let sum = 0;
    for (const c of stream.channels) sum += c.values[(start + k) % stream.ring];
    epoch[k] = sum / stream.channels.length;
  }
  return baselined(epoch, true);
}

// A made-up response: slow noise, a small bump at 200 ms, and an N400 scaled by surprisal.
function epochSimulated(bits) {
  const epoch = new Float32Array(SAMPLES);
  let drift = 0;
  for (let k = 0; k < SAMPLES; k++) {
    drift = 0.97 * drift + 0.9 * (Math.random() * 2 - 1);
    const ms = msAt(k);
    const p2 = 2 * Math.exp(-(((ms - 200) / 50) ** 2));
    const n400 = -0.4 * bits * Math.exp(-(((ms - 400) / 90) ** 2));
    epoch[k] = 1.2 * drift + p2 + n400; // single words are noisier than this in reality
  }
  return baselined(epoch, false);
}

function baselined(epoch, reject) {
  const pre = Math.round((BEFORE_MS * EEG_SAMPLE_RATE) / 1000);
  let base = 0;
  for (let k = 0; k < pre; k++) base += epoch[k];
  base /= pre;
  let lo = Infinity;
  let hi = -Infinity;
  for (let k = 0; k < epoch.length; k++) {
    epoch[k] -= base;
    lo = Math.min(lo, epoch[k]);
    hi = Math.max(hi, epoch[k]);
  }
  return reject && hi - lo > REJECT_UV ? null : epoch;
}

// The brain's surprise for an epoch: how far it swings negative from 300 to 500 ms.
function n400(epoch) {
  let sum = 0;
  let count = 0;
  for (let k = 0; k < epoch.length; k++) {
    const ms = msAt(k);
    if (ms >= N400_MS[0] && ms <= N400_MS[1]) {
      sum += epoch[k];
      count++;
    }
  }
  return -sum / count;
}

$('connect').addEventListener('click', async () => {
  if (muse) {
    await muse.disconnect();
    return;
  }
  stream.reset();
  clock = null;
  muse = new Muse();
  muse.onEeg = (ch, seq, samples) => {
    stream.add(ch, seq, samples);
    if (stream.channels.every((c) => c.first !== null)) {
      clock = { end: Math.min(...stream.channels.map((c) => c.end)), at: performance.now() };
    }
  };
  muse.onDisconnect = () => {
    muse = null;
    $('connect').textContent = 'Connect';
  };
  try {
    await muse.connect();
    $('connect').textContent = 'Disconnect';
    $('source').value = 'headband';
  } catch (err) {
    console.error(err);
    muse = null;
  }
});

// ---- Reading ----

const trials = []; // { bits, epoch, brain }
let reading = null; // the timer while reading

function addWord(i) {
  const { word, bits } = scored[i];
  const el = document.createElement('span');
  el.className = 'w now';
  el.innerHTML = '<span></span><i class="model"></i><i class="brain"></i>';
  el.firstChild.textContent = word;
  el.querySelector('.model').style.opacity = Math.min(1, bits / BITS_FULL);
  el.querySelector('.brain').style.opacity = 0;
  el.title = `model: ${bits.toFixed(1)} bits`;
  passage.querySelector('.now')?.classList.remove('now');
  passage.append(el);
  passage.scrollTop = passage.scrollHeight;
  return el;
}

function showWord(i) {
  if (i >= scored.length) {
    stopReading();
    status(`Done: ${trials.length} words with a brain response. Read again to add more.`);
    return;
  }
  const { bits } = scored[i];
  rsvp.textContent = scored[i].word;
  rsvp.classList.remove('fixation');
  const shownAt = performance.now();
  const el = addWord(i);
  setTimeout(() => {
    rsvp.textContent = '+';
    rsvp.classList.add('fixation');
  }, WORD_MS);
  // Once the whole epoch has arrived (plus a little for Bluetooth), measure the response.
  setTimeout(() => {
    const epoch = $('source').value === 'simulated' ? epochSimulated(bits) : epochFromHeadband(shownAt);
    if (!epoch) {
      el.title += ', brain: left out (no data or a blink)';
      return;
    }
    const brain = n400(epoch);
    trials.push({ bits, epoch, brain });
    el.title += `, brain: ${brain.toFixed(1)} µV`;
    el.dataset.brain = String(brain);
    restyleBrain();
    drawPlots();
  }, AFTER_MS + 250);
  reading = setTimeout(() => showWord(i + 1), Number($('pace').value));
}

// The brain's marks, each against the spread of all responses so far (z-score, 0 to 2.5).
function restyleBrain() {
  const values = trials.map((t) => t.brain);
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const sd = Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / values.length) || 1;
  for (const el of passage.querySelectorAll('.w[data-brain]')) {
    const z = (Number(el.dataset.brain) - mean) / sd;
    el.querySelector('.brain').style.opacity = Math.max(0.05, Math.min(1, (z + 1) / 2.5));
  }
}

function stopReading() {
  clearTimeout(reading);
  reading = null;
  rsvp.textContent = '+';
  rsvp.classList.add('fixation');
  $('read').textContent = 'Read';
}

$('read').addEventListener('click', () => {
  if (reading) return stopReading();
  if ($('source').value === 'headband' && !muse) {
    status('Connect the headband first, or choose Simulated.');
    return;
  }
  passage.textContent = '';
  $('read').textContent = 'Stop';
  status('Reading…');
  reading = setTimeout(() => showWord(0), 1000);
});

// ---- Plots ----

function canvasContext(canvas) {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * dpr;
  canvas.height = canvas.clientHeight * dpr;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.font = '11px system-ui, sans-serif';
  return { ctx, w: canvas.clientWidth, h: canvas.clientHeight };
}

function drawPlots() {
  drawErp();
  drawScatter();
}

// Average brain response for the third of words the model found least surprising, and the
// third it found most, from 100 ms before the word to 800 ms after; the N400 window shaded.
function drawErp() {
  const { ctx, w, h } = canvasContext($('erp'));
  const pad = { l: 34, r: 8, t: 8, b: 18 };
  const x = (ms) => pad.l + ((ms + BEFORE_MS) / (BEFORE_MS + AFTER_MS)) * (w - pad.l - pad.r);
  const scale = 8; // µV from the middle to the edge
  const y = (uv) => pad.t + (h - pad.t - pad.b) / 2 - (uv / scale) * ((h - pad.t - pad.b) / 2);
  ctx.fillStyle = '#141414';
  ctx.fillRect(x(N400_MS[0]), pad.t, x(N400_MS[1]) - x(N400_MS[0]), h - pad.t - pad.b);
  ctx.strokeStyle = '#333';
  ctx.beginPath();
  ctx.moveTo(pad.l, y(0));
  ctx.lineTo(w - pad.r, y(0));
  ctx.moveTo(x(0), pad.t);
  ctx.lineTo(x(0), h - pad.b);
  ctx.stroke();
  ctx.fillStyle = '#666';
  ctx.fillText('0', x(0) - 3, h - 4);
  ctx.fillText('0.4 s', x(400) - 12, h - 4);
  ctx.fillText('0.8 s', x(800) - 26, h - 4);
  ctx.fillText(`+${scale} µV`, 0, y(scale) + 8);
  ctx.fillText(`−${scale}`, 0, y(-scale));
  if (trials.length < 6) {
    ctx.fillText('Waiting for words…', pad.l + 8, pad.t + 14);
    return;
  }
  const sorted = trials.slice().sort((a, b) => a.bits - b.bits);
  const third = Math.floor(sorted.length / 3);
  const groups = [
    { trials: sorted.slice(0, third), colour: '#dfe9ff', name: 'least surprising' },
    { trials: sorted.slice(-third), colour: '#7fc8ff', name: 'most surprising' },
  ];
  groups.forEach((g, gi) => {
    ctx.strokeStyle = g.colour;
    ctx.lineWidth = gi ? 2 : 1.25;
    ctx.beginPath();
    for (let k = 0; k < SAMPLES; k++) {
      const mean = g.trials.reduce((s, t) => s + t.epoch[k], 0) / g.trials.length;
      if (k) ctx.lineTo(x(msAt(k)), y(mean));
      else ctx.moveTo(x(msAt(k)), y(mean));
    }
    ctx.stroke();
    ctx.fillStyle = g.colour;
    ctx.fillText(`${g.name} (${g.trials.length})`, w - pad.r - 140, pad.t + 12 + gi * 14);
  });
}

// One dot per word: the model's surprisal across, the brain's N400 up; with the correlation.
function drawScatter() {
  const { ctx, w, h } = canvasContext($('scatter'));
  const pad = { l: 8, r: 8, t: 8, b: 18 };
  if (!trials.length) return;
  const brains = trials.map((t) => t.brain);
  const lo = Math.min(...brains);
  const hi = Math.max(...brains);
  const most = Math.max(...trials.map((t) => t.bits), 1);
  const x = (bits) => pad.l + (bits / most) * (w - pad.l - pad.r);
  const y = (b) => h - pad.b - ((b - lo) / (hi - lo || 1)) * (h - pad.t - pad.b);
  ctx.strokeStyle = '#333';
  ctx.strokeRect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);
  ctx.fillStyle = '#ffb36b';
  for (const t of trials) {
    ctx.beginPath();
    ctx.arc(x(t.bits), y(t.brain), 2.5, 0, 2 * Math.PI);
    ctx.fill();
  }
  const n = trials.length;
  const mx = trials.reduce((s, t) => s + t.bits, 0) / n;
  const my = brains.reduce((s, b) => s + b, 0) / n;
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (const t of trials) {
    sxy += (t.bits - mx) * (t.brain - my);
    sxx += (t.bits - mx) ** 2;
    syy += (t.brain - my) ** 2;
  }
  const r = sxy / Math.sqrt(sxx * syy || 1);
  ctx.fillStyle = '#888';
  ctx.fillText('model surprise →', pad.l + 4, h - 4);
  ctx.save();
  ctx.translate(pad.l + 12, h - pad.b - 4);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText('brain surprise →', 0, 0);
  ctx.restore();
  ctx.fillText(`r = ${r.toFixed(2)} (${n} words)`, w - pad.r - 110, pad.t + 14);
}

// ---- Panel ----

$('panel-toggle').addEventListener('click', () => {
  const collapsed = document.body.classList.toggle('collapsed');
  $('panel-toggle').textContent = collapsed ? '☰' : '›';
});

drawPlots();
