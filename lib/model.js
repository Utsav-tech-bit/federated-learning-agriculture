
const D = 8; // 7 features + bias
const K = 4; // crops

const zeros = () => Array.from({ length: D }, () => new Array(K).fill(0));
const clone = (W) => W.map((r) => r.slice());

function softmax(z) {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

function logits(W, x) {
  const z = new Array(K).fill(0);
  for (let d = 0; d < D; d++) for (let k = 0; k < K; k++) z[k] += x[d] * W[d][k];
  return z;
}

function predictProba(W, x) { return softmax(logits(W, x)); }

function accuracy(W, X, y) {
  let ok = 0;
  for (let i = 0; i < X.length; i++) {
    const z = logits(W, X[i]);
    if (z.indexOf(Math.max(...z)) === y[i]) ok++;
  }
  return ok / X.length;
}


function trainLocal(W0, { X, y }, rng, epochs = 3, lr = 0.1, batch = 32) {
  const W = clone(W0);
  for (let e = 0; e < epochs; e++) {
    const idx = rng.shuffle(X.length);
    for (let i = 0; i < idx.length; i += batch) {
      const b = idx.slice(i, i + batch);
      const g = zeros();
      for (const t of b) {
        const p = predictProba(W, X[t]);
        p[y[t]] -= 1;
        for (let d = 0; d < D; d++) for (let k = 0; k < K; k++) g[d][k] += X[t][d] * p[k];
      }
      for (let d = 0; d < D; d++) for (let k = 0; k < K; k++) W[d][k] -= (lr * g[d][k]) / b.length;
    }
  }
  return W;
}

function sub(A, B) { return A.map((r, d) => r.map((v, k) => v - B[d][k])); }
function add(A, B) { return A.map((r, d) => r.map((v, k) => v + B[d][k])); }
function norm(A) { return Math.sqrt(A.reduce((s, r) => s + r.reduce((a, v) => a + v * v, 0), 0)); }
function scale(A, c) { return A.map((r) => r.map((v) => v * c)); }

function aggregate(updates) {
  const total = updates.reduce((s, u) => s + u.n, 0);
  let acc = zeros();
  for (const u of updates) acc = add(acc, scale(u.delta, u.n / total));
  return acc;
}


function privatise(delta, rng, sigma, clip = 5, nClients = 1) {
  const f = Math.min(1, clip / (norm(delta) + 1e-12));
  const c = scale(delta, f);
  return c.map((r) => r.map((v) => v + (rng.normal() * sigma * clip) / nClients));
}

module.exports = { D, K, zeros, clone, predictProba, accuracy, trainLocal, sub, add, aggregate, privatise };
