import { existsSync } from "node:fs";
import { defineConfig } from "@playwright/test";

const installedChrome = "C:/Program Files/Google/Chrome/Application/chrome.exe";
export default defineConfig({
  testDir: "./e2e",
  timeout: 55_000,
  workers: 1,
  use: {
    baseURL: "http://127.0.0.1:8765",
    launchOptions: { executablePath: process.env.MOE_BROWSER_EXECUTABLE ||
      (existsSync(installedChrome) ? installedChrome : undefined) },
  },
});
