// Lighthouse on every main screen of the app, served by tests/e2e_server.py (mock model, invented data).
// Run from web/: node scripts/lighthouse.mjs. Results: runs/lighthouse/<screen>.json and summary.json.
// Targets (section 9 of the plan): performance 90+, accessibility 95+.
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import * as chromeLauncher from "chrome-launcher";
import lighthouse from "lighthouse";
import desktopConfig from "lighthouse/core/config/desktop-config.js";

const ROOT = resolve(import.meta.dirname, "..", "..");
const OUT = join(ROOT, "runs", "lighthouse");
const PORT = 8798;
const BASE = `http://127.0.0.1:${String(PORT)}/`;
const SCREENS = ["ask", "files", "memory", "forge", "settings"];
const EDGE = String.raw`C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`;
const python = process.platform === "win32" ? join(ROOT, ".venv", "Scripts", "python.exe") : join(ROOT, ".venv", "bin", "python");

async function waitFor(url, seconds) {
  for (let i = 0; i < seconds * 4; i++) {
    try {
      if ((await fetch(url)).ok) return;
    } catch {
      // not up yet
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`${url} did not answer in ${String(seconds)} s`);
}

mkdirSync(OUT, { recursive: true });
const server = spawn(python, ["-m", "tests.e2e_server", "--port", String(PORT)], { cwd: ROOT, stdio: "ignore" });
let chrome;
try {
  await waitFor(`${BASE}api/health`, 60);
  chrome = await chromeLauncher.launch({
    chromePath: process.env.CHROME_PATH ?? EDGE,
    chromeFlags: ["--headless=new", "--no-first-run"],
  });
  const summary = {};
  for (const screen of SCREENS) {
    const url = `${BASE}#/${screen}`;
    // Lighthouse's own desktop preset (this is a laptop app): simulated 40 ms round trips, 10 Mbit/s and
    // no CPU slowdown. Setting formFactor alone keeps the mobile throttling.
    const result = await lighthouse(
      url,
      { port: chrome.port, output: "json", logLevel: "error", onlyCategories: ["performance", "accessibility", "best-practices"] },
      desktopConfig,
    );
    if (!result) throw new Error(`no result for ${screen}`);
    writeFileSync(join(OUT, `${screen}.json`), result.report);
    const c = result.lhr.categories;
    summary[screen] = {
      performance: Math.round((c.performance.score ?? 0) * 100),
      accessibility: Math.round((c.accessibility.score ?? 0) * 100),
      best_practices: Math.round((c["best-practices"].score ?? 0) * 100),
      lcp_ms: Math.round(result.lhr.audits["largest-contentful-paint"].numericValue ?? 0),
      tbt_ms: Math.round(result.lhr.audits["total-blocking-time"].numericValue ?? 0),
    };
    console.log(screen, JSON.stringify(summary[screen]));
  }
  writeFileSync(
    join(OUT, "summary.json"),
    JSON.stringify({ lighthouse: (await import("lighthouse/package.json", { with: { type: "json" } })).default.version, preset: "desktop", screens: summary, command: "cd web; node scripts/lighthouse.mjs" }, null, 2),
  );
} finally {
  await chrome?.kill();
  server.kill();
}
