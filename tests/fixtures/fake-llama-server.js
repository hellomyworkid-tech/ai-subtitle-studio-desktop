// Stands in for llama-server in tests: listens on --port, answers /health
// (after FAKE_LLAMA_DELAY_MS) and records how it was started.
const http = require("node:http");
const args = process.argv.slice(2);
const port = Number(args[args.indexOf("--port") + 1]);
if (process.env.FAKE_LLAMA_EXIT) {
  console.error("error: failed to load model (fake)");
  process.exit(1);
}
const readyAt = Date.now() + Number(process.env.FAKE_LLAMA_DELAY_MS || 0);
http.createServer((req, res) => {
  if (req.url === "/health") {
    const ready = Date.now() >= readyAt;
    res.writeHead(ready ? 200 : 503, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ status: ready ? "ok" : "loading model", args, apiKey: process.env.LLAMA_API_KEY || "" }));
    return;
  }
  res.writeHead(404);
  res.end();
}).listen(port, "127.0.0.1");
