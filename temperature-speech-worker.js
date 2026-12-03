// The Temperature page's voice, in a worker: Kokoro (82M), a small text-to-speech model,
// turns each piece of text the page sends into audio, one piece at a time, in order.
//
// Messages in: { type: 'load' }, { type: 'say', id, text, voice }, { type: 'clear' }.
// Messages out: { type: 'progress', percent }, { type: 'ready', device },
// { type: 'audio', id, samples, rate } (samples a Float32Array, or null if dropped by a
// clear), { type: 'error', message }.

// One self-contained bundle (Transformers.js, ONNX Runtime and an eSpeak phonemizer).
const KOKORO = 'https://cdn.jsdelivr.net/npm/kokoro-js@1.2.1/dist/kokoro.web.js';
const MODEL = 'onnx-community/Kokoro-82M-v1.0-ONNX';

// The page is cross-origin isolated (for its shared memory with the language model), so
// ONNX Runtime would try to start helper threads from the CDN, which the browser refuses.
// The bundle doesn't expose its thread setting, but it only goes multithreaded when it sees
// isolation: hide it.
Object.defineProperty(self, 'crossOriginIsolated', { value: false });

let tts = null;
let queue = Promise.resolve(); // pieces are spoken in the order they arrive
let clears = 0;

self.onmessage = ({ data }) => {
  if (data.type === 'load') load();
  else if (data.type === 'clear') clears++;
  else if (data.type === 'say') {
    const generation = clears;
    queue = queue.then(() => say(data, generation));
  }
};

async function load() {
  try {
    const { KokoroTTS } = await import(KOKORO);
    const progress = {};
    const progress_callback = (p) => {
      if (p.status !== 'progress' || !p.total) return;
      progress[p.file] = [p.loaded, p.total];
      const [loaded, total] = Object.values(progress).reduce(([a, b], [c, d]) => [a + c, b + d], [0, 0]);
      self.postMessage({ type: 'progress', percent: Math.round((100 * loaded) / total) });
    };
    // On the GPU at full precision where there is one (quantized builds sound wrong there);
    // otherwise 8-bit on the CPU.
    let device = 'wasm';
    if (self.navigator.gpu && (await self.navigator.gpu.requestAdapter().catch(() => null))) {
      try {
        tts = await KokoroTTS.from_pretrained(MODEL, { dtype: 'fp32', device: 'webgpu', progress_callback });
        device = 'webgpu';
      } catch (err) {
        console.warn('Kokoro on WebGPU failed, using the CPU:', err);
      }
    }
    if (!tts) tts = await KokoroTTS.from_pretrained(MODEL, { dtype: 'q8', device: 'wasm', progress_callback });
    self.postMessage({ type: 'ready', device });
  } catch (err) {
    self.postMessage({ type: 'error', message: err.message });
  }
}

async function say({ id, text, voice }, generation) {
  if (!tts || generation !== clears) {
    self.postMessage({ type: 'audio', id, samples: null });
    return;
  }
  try {
    const { audio, sampling_rate } = await tts.generate(text, { voice });
    self.postMessage({ type: 'audio', id, samples: audio, rate: sampling_rate }, [audio.buffer]);
  } catch (err) {
    self.postMessage({ type: 'error', message: err.message });
    self.postMessage({ type: 'audio', id, samples: null });
  }
}
