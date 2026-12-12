
const { runComparison } = require("../lib/federated");
const r = runComparison();
const pct = (v) => (v * 100).toFixed(1) + "%";
console.log("\nFederated Learning for Smart Agriculture - results");
console.log("---------------------------------------------------");
console.log("Local-only (mean of farms):", pct(r.localOnlyMean));
console.log("Local-only (worst farm)   :", pct(r.localOnlyWorst));
console.log("FedAvg                    :", pct(r.fedavg));
console.log("FedAvg + DP noise         :", pct(r.fedavgDP));
console.log("Centralized (no privacy)  :", pct(r.centralized));
