
const CROPS = ["Rice", "Wheat", "Maize", "Sugarcane"];
const FEATURES = ["N", "P", "K", "Temperature (C)", "Humidity (%)", "pH", "Rainfall (mm)"];
const PROFILE = [
  [80, 45, 40, 26, 82, 6.3, 230], // Rice
  [100, 50, 40, 18, 55, 6.8, 80], // Wheat
  [90, 55, 25, 24, 65, 6.2, 100], // Maize
  [110, 35, 60, 30, 72, 7.0, 150], // Sugarcane
];
const SPREAD = [15, 10, 10, 3, 8, 0.4, 35];


const MU = FEATURES.map((_, j) => PROFILE.reduce((s, p) => s + p[j], 0) / PROFILE.length);
const SD = FEATURES.map((_, j) => {
  const v = PROFILE.reduce((s, p) => s + (p[j] - MU[j]) ** 2, 0) / PROFILE.length;
  return Math.sqrt(v + SPREAD[j] ** 2);
});

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeRng(seed) {
  const r = mulberry32(seed);
  return {
    next: r,
    normal() {
      let u = 0;
      while (u === 0) u = r();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
    },
    int(a, b) { return a + Math.floor(r() * (b - a)); },
    choice(p) {
      const x = r(); let c = 0;
      for (let i = 0; i < p.length; i++) { c += p[i]; if (x < c) return i; }
      return p.length - 1;
    },
    shuffle(n) {
      const a = [...Array(n).keys()];
      for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
      return a;
    },
  };
}

function normalise(raw) {
  return [...raw.map((v, j) => (v - MU[j]) / SD[j]), 1]; // + bias term
}

function makeSamples(rng, n, probs, shift) {
  const X = [], y = [];
  for (let i = 0; i < n; i++) {
    const c = rng.choice(probs);
    const raw = PROFILE[c].map((m, j) => m + rng.normal() * SPREAD[j] + shift[j]);
    X.push(normalise(raw)); y.push(c);
  }
  return { X, y };
}


function farmData(farmId) {
  const rng = makeRng(1000 + farmId);
  const w = CROPS.map(() => rng.next() ** 2 + 0.05);
  const s = w.reduce((a, b) => a + b, 0);
  const probs = w.map((x) => x / s);
  const shift = SPREAD.map((sp) => rng.normal() * sp * 0.25);
  return makeSamples(rng, rng.int(120, 300), probs, shift);
}


function testData() {
  return makeSamples(makeRng(999), 1200, [0.25, 0.25, 0.25, 0.25], SPREAD.map(() => 0));
}

module.exports = { CROPS, FEATURES, PROFILE, SPREAD, makeRng, normalise, farmData, testData };
