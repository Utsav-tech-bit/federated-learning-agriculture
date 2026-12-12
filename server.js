
const express = require("express");
const path = require("path");
const { spawn } = require("child_process");
const { CROPS, FEATURES, normalise, testData } = require("./lib/data");
const M = require("./lib/model");
const { runComparison, N_FARMS, ROUNDS } = require("./lib/federated");

const app = express();
app.use(express.json({ limit: "1mb" }));
app.use(express.static(path.join(__dirname, "public")));

const test = testData();
let state;
function reset() {
  state = { round: 1, W: M.zeros(), pending: new Map(), history: [], done: false, info: {} };
}
reset();

let comparisonCache = null;

app.get("/api/model", (req, res) => {
  res.json({ round: state.round, weights: state.W, done: state.done, totalRounds: ROUNDS });
});


app.post("/api/update", (req, res) => {
  const { farmId, round, delta, n } = req.body || {};
  if (state.done) return res.status(410).json({ error: "training finished" });
  if (round !== state.round) return res.status(409).json({ error: "stale round", round: state.round });
  if (!Array.isArray(delta) || delta.length !== M.D || !Number.isFinite(n) || n <= 0)
    return res.status(400).json({ error: "bad update" });
  state.pending.set(farmId, { delta, n });
  const prev = state.info[farmId] || { rounds: 0 };
  state.info[farmId] = { n, rounds: prev.rounds + 1 };

  if (state.pending.size >= N_FARMS) {
    state.W = M.add(state.W, M.aggregate([...state.pending.values()]));
    const acc = M.accuracy(state.W, test.X, test.y);
    state.history.push({ round: state.round, accuracy: Math.round(acc * 10000) / 10000 });
    console.log(`Round ${state.round}/${ROUNDS} aggregated - test accuracy ${(acc * 100).toFixed(1)}%`);
    state.pending = new Map();
    state.round++;
    if (state.round > ROUNDS) state.done = true;
  }
  res.json({ ok: true, round: state.round });
});

app.get("/api/status", (req, res) => {
  res.json({
    round: state.round, totalRounds: ROUNDS, farmsExpected: N_FARMS,
    farmsReported: state.pending.size, reported: [...state.pending.keys()], farms: state.info,
    done: state.done, history: state.history,
  });
});

app.post("/api/predict", (req, res) => {
  const f = req.body && req.body.features;
  if (!Array.isArray(f) || f.length !== FEATURES.length || f.some((v) => !Number.isFinite(v)))
    return res.status(400).json({ error: `send ${FEATURES.length} numeric features`, order: FEATURES });
  const p = M.predictProba(state.W, normalise(f));
  const ranked = CROPS.map((c, i) => ({ crop: c, probability: Math.round(p[i] * 1000) / 1000 }))
    .sort((a, b) => b.probability - a.probability);
  res.json({ recommended: ranked[0].crop, ranking: ranked, trainedRounds: state.history.length });
});


app.post("/api/simulate", (req, res) => {
  if (!comparisonCache) comparisonCache = runComparison();
  res.json(comparisonCache);
});

let farmProcs = [];
app.post("/api/start", (req, res) => {
  farmProcs.forEach((p) => p.kill()); farmProcs = [];
  reset();
  for (let i = 1; i <= N_FARMS; i++) {
    farmProcs.push(spawn(process.execPath, [path.join(__dirname, "client", "farm-client.js"), String(i), `http://localhost:${PORT}`],
      { cwd: __dirname, stdio: "ignore", env: { ...process.env, STEP_DELAY: "350" } }));
  }
  res.json({ ok: true });
});

app.post("/api/reset", (req, res) => { reset(); res.json({ ok: true }); });

const PORT = process.env.PORT || 3000;
if (require.main === module) {
  app.listen(PORT, () => console.log(`FL server running: http://localhost:${PORT}  (waiting for ${N_FARMS} farms)`));
}
module.exports = app;
