import { defineConfig } from "@playwright/test";

// Browser tests run against the real backend with a scripted mock model and invented data
// (tests/e2e_server.py). Chromium checks use the Microsoft Edge that ships with Windows, so no
// browser is downloaded; set PW_CHANNEL=chrome where Google Chrome is installed instead.
const PORT = 8799;
const python = process.platform === "win32" ? String.raw`.venv\Scripts\python.exe` : ".venv/bin/python";

export default defineConfig({
  testDir: "./e2e",
  outputDir: "../.cache/playwright/results",
  timeout: 30_000,
  workers: 1,
  reporter: [["list"]],
  use: {
    baseURL: `http://127.0.0.1:${String(PORT)}`,
    channel: process.env.PW_CHANNEL ?? "msedge",
    trace: "off",
    screenshot: "off",
    // Voice tests: Chromium's built-in fake microphone (a repeating beep) with permission granted.
    permissions: ["microphone"],
    launchOptions: { args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"] },
  },
  webServer: {
    command: `${python} -m tests.e2e_server --port ${String(PORT)}`,
    cwd: "..",
    url: `http://127.0.0.1:${String(PORT)}/api/health`,
    reuseExistingServer: false,
    timeout: 60_000,
  },
});
