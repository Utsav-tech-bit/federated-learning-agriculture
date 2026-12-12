
const { farmData, makeRng } = require("../lib/data");
const M = require("../lib/model");

const farmId = Number(process.argv[2] || 1);
const server = process.argv[3] || "http://localhost:3000";
const dpSigma = Number(process.env.DP_SIGMA || 0); 
const data = farmData(farmId);
const rng = makeRng(5000 + farmId);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function main() {
  console.log(`[Farm ${farmId}] ${data.X.length} private samples, DP sigma=${dpSigma}`);
  let lastRound = 0;
  for (;;) {
    try {
      const m = await (await fetch(`${server}/api/model`)).json();
      if (m.done) { console.log(`[Farm ${farmId}] training complete`); return; }
      if (m.round === lastRound) { await sleep(100); continue; }

      let delta = M.sub(M.trainLocal(m.weights, data, rng, 3), m.weights);
      if (dpSigma > 0) delta = M.privatise(delta, rng, dpSigma, 5, Number(process.env.N_FARMS || 8));
      const r = await fetch(`${server}/api/update`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ farmId, round: m.round, delta, n: data.X.length }),
      });
      if (r.ok) { lastRound = m.round; await sleep(Number(process.env.STEP_DELAY || 0)); }
      else await sleep(100);
    } catch (e) {
     
      await sleep(500);
    }
  }
}
main();
