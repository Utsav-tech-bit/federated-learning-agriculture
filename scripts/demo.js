
const { spawn } = require("child_process");
const path = require("path");
const root = path.join(__dirname, "..");
const N = 8, PORT = process.env.PORT || 3000;
const URL = `http://localhost:${PORT}`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const server = spawn("node", ["server.js"], { cwd: root, stdio: "inherit", env: { ...process.env, PORT } });
server.on("exit", (code) => { if (code) { console.error("Server stopped. Is port " + PORT + " already in use?"); process.exit(1); } });

async function waitForServer() {
  for (let i = 0; i < 60; i++) {
    try { await fetch(`${URL}/api/status`); return true; } catch { await sleep(500); }
  }
  return false;
}

(async () => {
  if (!(await waitForServer())) { console.error("Server did not start in 30 seconds."); server.kill(); process.exit(1); }
  let finished = 0;
  for (let i = 1; i <= N; i++) {
    const c = spawn("node", ["client/farm-client.js", String(i), URL], { cwd: root, stdio: "inherit" });
    c.on("exit", () => {
      if (++finished === N) console.log(`\nFederated training finished. Open ${URL} to try the crop recommender.\n(Press Ctrl+C to stop the server.)`);
    });
  }
})();
process.on("SIGINT", () => { server.kill(); process.exit(); });
