
const { farmData, testData, makeRng } = require("./data");
const M = require("./model");

const N_FARMS = 8, ROUNDS = 40, LOCAL_EPOCHS = 3;

function fedavg(farms, test, dpSigma = 0, seed = 7) {
  const rng = makeRng(seed);
  let W = M.zeros();
  const hist = [];
  for (let r = 0; r < ROUNDS; r++) {
    const updates = farms.map((f) => {
      let delta = M.sub(M.trainLocal(W, f, rng, LOCAL_EPOCHS), W);
      if (dpSigma > 0) delta = M.privatise(delta, rng, dpSigma, 5, farms.length);
      return { delta, n: f.X.length };
    });
    W = M.add(W, M.aggregate(updates));
    hist.push(M.accuracy(W, test.X, test.y));
  }
  return { W, hist };
}

function runComparison() {
  const farms = Array.from({ length: N_FARMS }, (_, i) => farmData(i + 1));
  const test = testData();
  const rng = makeRng(11);

  const localAcc = farms.map((f) =>
    M.accuracy(M.trainLocal(M.zeros(), f, rng, ROUNDS * LOCAL_EPOCHS), test.X, test.y));

  const pooled = { X: farms.flatMap((f) => f.X), y: farms.flatMap((f) => f.y) };
  const central = M.accuracy(M.trainLocal(M.zeros(), pooled, rng, ROUNDS * LOCAL_EPOCHS), test.X, test.y);

  const fed = fedavg(farms, test);
  const dp = fedavg(farms, test, 0.3);
  const mean = localAcc.reduce((a, b) => a + b, 0) / localAcc.length;
  const r4 = (v) => Math.round(v * 10000) / 10000;

  return {
    farms: N_FARMS, rounds: ROUNDS, farmSizes: farms.map((f) => f.X.length),
    localOnlyMean: r4(mean), localOnlyWorst: r4(Math.min(...localAcc)),
    centralized: r4(central), fedavg: r4(fed.hist.at(-1)), fedavgDP: r4(dp.hist.at(-1)),
    fedavgHistory: fed.hist.map(r4), dpHistory: dp.hist.map(r4),
  };
}

module.exports = { runComparison, N_FARMS, ROUNDS, LOCAL_EPOCHS };
