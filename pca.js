// Principal axes of a stream of vectors, tracked live: a running covariance (over about
// `seconds`), whose top `count` eigenvectors are the target axes. Targets are re-solved a
// few times a second and matched to the shown axes in order and sign; the shown axes then
// glide towards them and are kept perpendicular, so a figure drawn on them turns gently
// instead of jumping when the directions shift. (Bineural's whole-head view does the same
// with its own copy.)

const SOLVE_EVERY_MS = 200;
const GLIDE_S = 2;

export class PrincipalAxes {
  constructor(dimensions, { count = 3, seconds = 20, rate = 64 } = {}) {
    this.n = dimensions;
    this.count = count;
    this.slow = 1 - Math.exp(-1 / (seconds * rate));
    this.minSamples = rate; // a second of data before the first solve
    this.reset();
  }

  reset() {
    this.covariance = new Float64Array(this.n * this.n);
    this.samples = 0;
    this.target = null;
    this.axes = null; // the axes to draw on, gliding towards the target
    this.solvedAt = -Infinity;
    this.glidedAt = null;
  }

  add(v) {
    const { n } = this;
    const w = Math.max(1 / ++this.samples, this.slow);
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) this.covariance[r * n + c] += w * (v[r] * v[c] - this.covariance[r * n + c]);
    }
  }

  // Call once a frame; returns the axes (count unit vectors), or null before enough data.
  update(now) {
    if (this.samples < this.minSamples) return null;
    if (now - this.solvedAt >= SOLVE_EVERY_MS) {
      this.solvedAt = now;
      const { values, vectors } = eigenSymmetric(this.covariance, this.n);
      const order = values.map((_, k) => k).sort((a, b) => values[b] - values[a]);
      const fresh = order.slice(0, this.count).map((k) => vectors[k]);
      if (!this.axes) {
        this.axes = fresh;
        this.target = fresh;
      } else {
        // Match each shown axis to the most similar new one, flipping its sign if needed.
        const unused = new Set(fresh);
        this.target = this.axes.map((shown) => {
          let best = null;
          for (const v of unused) if (!best || Math.abs(dot(shown, v)) > Math.abs(dot(shown, best))) best = v;
          unused.delete(best);
          return dot(shown, best) < 0 ? best.map((x) => -x) : best;
        });
      }
    }
    const dt = this.glidedAt === null ? 0 : (now - this.glidedAt) / 1000;
    this.glidedAt = now;
    const w = 1 - Math.exp(-dt / GLIDE_S);
    const moved = this.axes.map((axis, k) => axis.map((x, c) => x + w * (this.target[k][c] - x)));
    const straight = [];
    for (const [k, v] of moved.entries()) {
      let u = v;
      for (const done of straight) {
        const d = dot(u, done);
        u = u.map((x, c) => x - d * done[c]);
      }
      const length = Math.hypot(...u);
      straight.push(length > 1e-6 ? u.map((x) => x / length) : this.axes[k]);
    }
    this.axes = straight;
    return this.axes;
  }

  // Projects v onto the current axes.
  project(v) {
    return this.axes.map((axis) => dot(axis, v));
  }
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

// Eigen-decomposition of a symmetric n x n matrix (row-major) by cyclic Jacobi rotations.
// Returns the eigenvalues and the matching unit eigenvectors.
export function eigenSymmetric(matrix, n) {
  const a = Float64Array.from(matrix);
  const v = new Float64Array(n * n);
  for (let i = 0; i < n; i++) v[i * n + i] = 1;
  for (let sweep = 0; sweep < 30; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p * n + q] ** 2;
    if (off < 1e-18) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q];
        if (Math.abs(apq) < 1e-30) continue;
        const theta = (a[q * n + q] - a[p * n + p]) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k * n + p];
          const akq = a[k * n + q];
          a[k * n + p] = c * akp - s * akq;
          a[k * n + q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p * n + k];
          const aqk = a[q * n + k];
          a[p * n + k] = c * apk - s * aqk;
          a[q * n + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = v[k * n + p];
          const vkq = v[k * n + q];
          v[k * n + p] = c * vkp - s * vkq;
          v[k * n + q] = s * vkp + c * vkq;
        }
      }
    }
  }
  const values = Array.from({ length: n }, (_, i) => a[i * n + i]);
  const vectors = Array.from({ length: n }, (_, k) => Array.from({ length: n }, (_, r) => v[r * n + k]));
  return { values, vectors };
}
