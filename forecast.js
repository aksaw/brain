// A live predictor for multichannel EEG: a vector autoregressive model (each channel's next
// value as a weighted sum of every channel's last `order` values), fitted continuously by
// recursive least squares with a forgetting factor, so it tracks the wearer as their
// rhythms change. Autoregressive models are the classic parametric model of EEG (Pardey,
// Roberts & Tarassenko 1996).
//
// Works on samples at whatever rate it's fed (the page feeds it 64 Hz). It can roll its
// model forward from the newest samples to forecast the next steps.

export class VarPredictor {
  constructor(channels, { order = 12, memory = 512, initial = 100 } = {}) {
    this.channels = channels;
    this.order = order;
    this.size = channels * order; // regressors
    this.initial = initial;
    this.setMemory(memory);
    this.reset();
  }

  // Memory in samples: older samples weigh less, by a factor e each `memory` samples.
  setMemory(memory) {
    this.lambda = 1 - 1 / memory;
  }

  reset() {
    const { size, channels } = this;
    this.weights = Array.from({ length: channels }, () => new Float64Array(size));
    this.P = new Float64Array(size * size); // inverse correlation of the regressors
    for (let i = 0; i < size; i++) this.P[i * size + i] = this.initial;
    this.history = []; // the newest `order` samples, newest first
    this.seen = 0;
  }

  // Regressor vector from a history (newest first): [ch0 lag1, ch1 lag1, ..., ch0 lag2, ...].
  #regressors(history) {
    const phi = new Float64Array(this.size);
    for (let lag = 0; lag < this.order; lag++) {
      const v = history[lag];
      for (let c = 0; c < this.channels; c++) phi[lag * this.channels + c] = v[c];
    }
    return phi;
  }

  #predictOne(phi) {
    return this.weights.map((w) => {
      let s = 0;
      for (let i = 0; i < this.size; i++) s += w[i] * phi[i];
      return s;
    });
  }

  ready() {
    return this.history.length === this.order;
  }

  // Learns from the next sample (an array of channel values).
  add(sample) {
    if (this.ready()) {
      const { size, P, lambda } = this;
      const phi = this.#regressors(this.history);
      const Pphi = new Float64Array(size);
      let denominator = lambda;
      for (let r = 0; r < size; r++) {
        let s = 0;
        for (let c = 0; c < size; c++) s += P[r * size + c] * phi[c];
        Pphi[r] = s;
        denominator += phi[r] * s;
      }
      const gain = Pphi.map((x) => x / denominator);
      const predicted = this.#predictOne(phi);
      for (let ch = 0; ch < this.channels; ch++) {
        const error = sample[ch] - predicted[ch];
        const w = this.weights[ch];
        for (let i = 0; i < size; i++) w[i] += gain[i] * error;
      }
      // P = (P - gain * Pphi^T) / lambda, kept symmetric; reined in if it winds up (as it
      // does when the input goes flat, e.g. the headband is off).
      let trace = 0;
      for (let r = 0; r < size; r++) {
        for (let c = r; c < size; c++) {
          const value = (P[r * size + c] - gain[r] * Pphi[c]) / lambda;
          P[r * size + c] = value;
          P[c * size + r] = value;
        }
        trace += P[r * size + r];
      }
      if (trace > this.initial * size * 10) {
        const shrink = (this.initial * size) / trace;
        for (let i = 0; i < P.length; i++) P[i] *= shrink;
      }
    }
    this.history.unshift(sample);
    if (this.history.length > this.order) this.history.pop();
    this.seen++;
  }

  // The next `steps` samples, rolled forward from the newest ones; null until ready.
  forecast(steps) {
    if (!this.ready()) return null;
    const history = this.history.slice();
    const out = [];
    for (let k = 0; k < steps; k++) {
      const next = this.#predictOne(this.#regressors(history));
      out.push(next);
      history.unshift(next);
      history.pop();
    }
    return out;
  }
}
