// The Temperature page's language model, in a worker so its CPU inference doesn't freeze
// the page. The page sends the live temperature (ten times a second) and commands; the
// worker sends back text as it's written, each piece with the temperature it was written
// at.
//
// Messages in: { type: 'load' }, { type: 'temperature', value, retention },
// { type: 'shared', buffer } (a SharedArrayBuffer holding [temperature, retention, jolt
// count], read at every token; when the page can provide one, it replaces the temperature
// and jolt messages), { type: 'jolt' },
// { type: 'latinOnly', value },
// { type: 'write', seed },
// { type: 'hold', value } (pause between bursts while the page's voice catches up),
// { type: 'stop' }, { type: 'clear' }.
// Messages out: { type: 'progress', percent }, { type: 'ready', model, device },
// { type: 'text', text, temperature }, { type: 'rate', tokensPerSecond },
// { type: 'stopped' }, { type: 'error', message }.

const TRANSFORMERS = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2';
// The base model (not the chat one, which drifts into quizzes and answers): it simply
// carries the text on. Run as 8-bit on the CPU: the 4-bit WebGPU build (q4f16) wrote
// garbage even greedily in testing.
const MODEL = 'onnx-community/Qwen2.5-0.5B';
const DEVICE = 'wasm';
const DTYPE = 'q8';
const CONTEXT_CHARS = 800; // how much of the text so far the model sees
// The base model has seen a great deal of exam and question-and-answer material and drifts
// into multiple-choice polls. Two things keep it to prose: a header read before the text
// every time (never shown) that frames it as a novel, without exam words such as
// "passage"; and, at the start of a line (nothing but spaces since the last line break),
// ruling out the tokens that would open an option or exam line (A., B), (c), 1, 2., IV.,
// bullets, Question, Answer, Options).
const PREAMBLE = 'A Novel\n\nChapter One\n\n';
const OPENS_EXAM_LINE = /^\s*(\(?[A-Ea-e][.):]?|\(?\d{1,2}[.):]?|\(?[IVXivx]{1,4}[.):]|[-*•]|Question|Answer|Options?|Choices?)\s*$/;
// Tokens per generate call. A message (such as a new temperature) can't get in during a
// call, so short calls keep the temperature current, at the cost of re-reading the
// context each time.
const CHUNK_TOKENS = 16;

// Qwen is trained on a great deal of Chinese (among others): at higher temperatures a
// Chinese token now and then gets sampled, and once it's in the context the model carries
// on in Chinese for good. With latinOnly, every token that isn't Latin letters, digits,
// punctuation or spaces (and every special token) is ruled out before sampling.
const LATIN = /^[\s\x21-\x7E\u00A0-\u024F\u2010-\u2027\u2030-\u205E]*$/;
const FIRST_SPECIAL = 151643; // Qwen's special tokens (<|endoftext|> and the chat markers)

let lm = null;
let temperature = 1;
let latinOnly = true;
let writing = false;
let held = false;
// The train of thought: each piece of text is read back for a while that depends on how
// calm the wearer was when it was written (retention, 0..1, from the page): fully calm,
// for the whole context window; half, for half as much later writing; not at all calm,
// barely past the burst it was written in. So less calm digressions are soon forgotten
// and the model returns to its earlier thread, rather than building on the incoherence
// (which, once in the context, a cool temperature can't undo).
let pieces = []; // remembered pieces, oldest first: { text, life, age } (in characters)
let retention = 1;
let shared = null;
// Jolts (the Two axes mode's muscle bursts): the sentence breaks off with a dash and a new
// paragraph starts, by forcing those tokens next.
const JOLT_TEXT = '\u2014\n\n';
let joltsSeen = 0;
let forced = []; // token ids still to force
let tokens = 0;

self.onmessage = ({ data }) => {
  if (data.type === 'shared') {
    shared = new Float32Array(data.buffer);
    joltsSeen = shared[2];
  } else if (data.type === 'jolt') forced = lm ? lm.joltIds.slice() : [];
  else if (data.type === 'temperature') {
    temperature = data.value;
    retention = data.retention ?? 1;
  }
  else if (data.type === 'latinOnly') latinOnly = data.value;
  else if (data.type === 'hold') held = data.value;
  else if (data.type === 'load') load();
  else if (data.type === 'write') write(data.seed);
  else if (data.type === 'stop') {
    writing = false;
    lm?.stopper.interrupt();
  } else if (data.type === 'clear') {
    pieces = [];
    forced = [];
  }
};

// Loads the model: from this project's models/ folder if it's there (served by serve.py,
// kept out of git), else from Hugging Face, after which the browser caches it.
async function load() {
  try {
    const { env, AutoTokenizer, AutoModelForCausalLM, TextStreamer, InterruptableStoppingCriteria } = await import(TRANSFORMERS);
    env.allowLocalModels = true;
    env.localModelPath = new URL('./models/', import.meta.url).href;
    // One thread: on the cross-origin-isolated page ONNX Runtime would otherwise try to
    // start helper workers from the CDN, which the browser refuses.
    env.backends.onnx.wasm.numThreads = 1;
    const progress = {};
    const progress_callback = (p) => {
      if (p.status !== 'progress' || !p.total) return;
      progress[p.file] = [p.loaded, p.total];
      const [loaded, total] = Object.values(progress).reduce(([a, b], [c, d]) => [a + c, b + d], [0, 0]);
      self.postMessage({ type: 'progress', percent: Math.round((100 * loaded) / total) });
    };
    const tokenizer = await AutoTokenizer.from_pretrained(MODEL, { progress_callback });
    const model = await AutoModelForCausalLM.from_pretrained(MODEL, { device: DEVICE, dtype: DTYPE, progress_callback });
    // Divides the scores by the current temperature, token by token. (The library calls
    // each logits processor as a plain function; its processor classes aren't exported.
    // Its own temperature setting isn't applied by its sampler in 3.0.2, hence this.)
    // Which tokens aren't Latin script, decided once by decoding the whole vocabulary
    // (about a tenth of a second). Byte fragments of multibyte characters count as not.
    const vocabulary = model.config.vocab_size;
    // Also, which tokens end a line, and which would open an option or exam line.
    const nonLatin = new Uint8Array(vocabulary);
    const endsLine = new Uint8Array(vocabulary);
    const blank = new Uint8Array(vocabulary); // spaces only, no line break
    const examOpeners = [];
    for (let id = 0; id < vocabulary; id++) {
      if (id >= FIRST_SPECIAL) {
        nonLatin[id] = 1;
        continue;
      }
      const text = tokenizer.decode([id]);
      nonLatin[id] = !text || text.includes('\uFFFD') || !LATIN.test(text) ? 1 : 0;
      endsLine[id] = /\n\s*$/.test(text) ? 1 : 0;
      blank[id] = text && /^[ \t]+$/.test(text) ? 1 : 0;
      if (text && OPENS_EXAM_LINE.test(text)) examOpeners.push(id);
    }
    const liveTemperature = (inputIds, logits) => {
      if (shared) {
        temperature = shared[0] || temperature;
        retention = shared[1];
        if (shared[2] !== joltsSeen) {
          joltsSeen = shared[2];
          forced = joltIds.slice();
        }
      }
      const t = Math.max(0.05, temperature);
      const scores = logits.data;
      for (let i = 0; i < scores.length; i++) scores[i] = latinOnly && nonLatin[i] ? -Infinity : scores[i] / t;
      // At the start of a line: skip back over spaces-only tokens to a line break.
      const ids = inputIds[0];
      let k = ids.length - 1;
      while (k > 0 && blank[Number(ids[k])]) k--;
      if (endsLine[Number(ids[k])]) for (const id of examOpeners) scores[id] = -Infinity;
      // A jolt: force its tokens, one per step.
      if (forced.length) {
        const id = forced.shift();
        const keep = scores[id];
        scores.fill(-Infinity);
        scores[id] = Number.isFinite(keep) ? keep : 0;
      }
      tokens++;
      return logits;
    };
    const joltIds = Array.from(tokenizer.encode(JOLT_TEXT, { add_special_tokens: false }));
    lm = { tokenizer, model, processor: liveTemperature, stopper: new InterruptableStoppingCriteria(), TextStreamer, joltIds };
    self.postMessage({ type: 'ready', model: MODEL, device: DEVICE });
  } catch (err) {
    self.postMessage({ type: 'error', message: err.message });
  }
}

// The text the model reads back: the newest pieces that are still within their memory
// span and fit the context window. Pieces that aren't are forgotten for good.
function remembered() {
  let budget = CONTEXT_CHARS;
  const kept = [];
  for (let i = pieces.length - 1; i >= 0; i--) {
    const piece = pieces[i];
    if (piece.age >= piece.life || budget <= 0) continue;
    kept.unshift(piece);
    budget -= piece.text.length;
  }
  pieces = kept;
  return kept.map((p) => p.text).join('');
}

async function write(seed) {
  if (!lm || writing) return;
  const { tokenizer, model, processor, stopper, TextStreamer } = lm;
  writing = true;
  stopper.reset();
  let since = performance.now();
  try {
    while (writing) {
      // Wait, between bursts, while the voice is behind (the time doesn't count against
      // the rate).
      if (held) {
        const from = performance.now();
        while (writing && held) await new Promise((resolve) => setTimeout(resolve, 50));
        since += performance.now() - from;
        if (!writing) break;
      }
      const inputs = tokenizer(PREAMBLE + (seed + remembered()).slice(-CONTEXT_CHARS));
      const streamer = new TextStreamer(tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (text) => {
          for (const piece of pieces) piece.age += text.length;
          pieces.push({ text, life: retention * CONTEXT_CHARS, age: 0 });
          self.postMessage({ type: 'text', text, temperature });
        },
      });
      await model.generate({
        ...inputs,
        max_new_tokens: CHUNK_TOKENS,
        do_sample: true,
        top_k: 0,
        logits_processor: [processor],
        stopping_criteria: stopper,
        streamer,
      });
      // Let waiting messages (the latest temperature, or stop) in before the next call.
      await new Promise((resolve) => setTimeout(resolve, 0));
      const now = performance.now();
      if (now - since > 2000) {
        self.postMessage({ type: 'rate', tokensPerSecond: tokens / ((now - since) / 1000) });
        tokens = 0;
        since = now;
      }
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: err.message });
  }
  writing = false;
  self.postMessage({ type: 'stopped' });
}
