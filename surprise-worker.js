// The Surprise page's language model, in a worker: scores how surprising each word of a
// passage is to the model (surprisal, in bits: -log2 of the probability it gave the word,
// summed over the word's tokens), in one pass over the whole passage.
//
// Messages in: { type: 'load' }, { type: 'score', text }.
// Messages out: { type: 'ready' }, { type: 'scores', words: [{ word, bits }] },
// { type: 'error', message }.

const TRANSFORMERS = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2';
const MODEL = 'onnx-community/Qwen2.5-0.5B';
// Read before the passage so its first word has some context to be surprising against.
const PREFIX = 'Here is a short story.\n\n';

let lm = null;

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'load') {
      const { env, AutoTokenizer, AutoModelForCausalLM } = await import(TRANSFORMERS);
      env.allowLocalModels = true;
      env.localModelPath = new URL('./models/', import.meta.url).href;
      env.backends.onnx.wasm.numThreads = 1;
      const tokenizer = await AutoTokenizer.from_pretrained(MODEL);
      const model = await AutoModelForCausalLM.from_pretrained(MODEL, { device: 'wasm', dtype: 'q8' });
      lm = { tokenizer, model };
      self.postMessage({ type: 'ready' });
    } else if (data.type === 'score') {
      self.postMessage({ type: 'scores', words: await score(data.text) });
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: err.message });
  }
};

async function score(text) {
  const { tokenizer, model } = lm;
  const full = PREFIX + text;
  const inputs = tokenizer(full);
  const { logits } = await model(inputs);
  const [, n, vocab] = logits.dims;
  const scores = logits.data;
  const ids = Array.from(inputs.input_ids.data, Number);

  // Each word's character span in the passage, and a running total of its surprisal.
  const words = [];
  for (const m of text.matchAll(/\S+/g)) words.push({ word: m[0], start: m.index, end: m.index + m[0].length, bits: 0 });

  let offset = 0; // characters of `full` covered by the tokens so far
  for (let i = 0; i < n; i++) {
    const piece = tokenizer.decode([ids[i]]);
    const start = offset + (piece.length - piece.trimStart().length) - PREFIX.length;
    offset += piece.length;
    if (i === 0 || start < 0) continue; // the prefix, or no context to predict from
    // -log2 p(token | everything before), from the previous position's scores.
    const base = (i - 1) * vocab;
    let max = -Infinity;
    for (let v = 0; v < vocab; v++) if (scores[base + v] > max) max = scores[base + v];
    let sum = 0;
    for (let v = 0; v < vocab; v++) sum += Math.exp(scores[base + v] - max);
    const bits = -(scores[base + ids[i]] - max - Math.log(sum)) / Math.LN2;
    const word = words.find((w) => start >= w.start && start < w.end) ?? words.findLast((w) => w.start <= start);
    if (word) word.bits += bits;
  }
  return words.map(({ word, bits }) => ({ word, bits }));
}
