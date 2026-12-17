/**
 * Headless Chromium runner with real hardware WebGPU.
 *
 * Serves the repository over loopback HTTP, imports the given module in a page and resolves
 * with whatever its `run()` returns. It never degrades silently: a missing Chromium, a crash
 * or a timeout all surface as `{ ok: false, error }`.
 */
import { spawn } from "node:child_process";
import { createReadStream, existsSync } from "node:fs";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { createServer } from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("../", import.meta.url));
const NVIDIA_ICD = "/usr/share/vulkan/icd.d/nvidia_icd.json";
const MIME = { ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".html": "text/html" };

export const CHROMIUM_FLAGS = Object.freeze([
  "--headless=new",
  "--enable-unsafe-webgpu",
  "--ignore-gpu-blocklist",
  "--enable-features=Vulkan",
  "--use-angle=vulkan",
  "--use-vulkan=native",
  "--disable-vulkan-surface",
  "--no-sandbox",
  "--disable-dev-shm-usage",
]);

export function findChromium() {
  const cache = `${process.env.HOME}/.cache/ms-playwright`;
  return [
    process.env.CHROME_PATH,
    `${cache}/chromium-1243/chrome-linux-arm64/chrome`,
    `${cache}/chromium-1243/chrome-linux64/chrome`,
    `${cache}/chromium-1208/chrome-linux-arm64/chrome`,
    `${cache}/chromium-1208/chrome-linux64/chrome`,
  ].find((p) => p && existsSync(p));
}

/**
 * @param {string} modulePath URL path (relative to the repository root) of a module exporting `run()`
 * @param {{ timeoutMs?: number, onLog?: (line: string) => void }} [options]
 * @returns {Promise<object>} `{ ok: true, ...result }` or `{ ok: false, error }`
 */
export async function runBrowser(modulePath, { timeoutMs = 900_000, onLog = (line) => console.log("[gpu]", line) } = {}) {
  const chrome = findChromium();
  if (!chrome) throw new Error("Chromium with WebGPU is required: set CHROME_PATH or install Playwright Chromium");
  let resolve;
  const done = new Promise((r) => (resolve = r));
  let stderr = "";
  const server = createServer((req, res) => {
    const pathname = new URL(req.url, "http://localhost").pathname;
    if (pathname === "/done" || pathname === "/log") {
      let body = "";
      req.on("data", (chunk) => (body += chunk));
      req.on("end", () => {
        res.end("ok");
        if (pathname === "/log") return onLog(body);
        try {
          resolve(JSON.parse(body));
        } catch (error) {
          resolve({ ok: false, error: String(error) });
        }
      });
      return;
    }
    if (pathname === "/") {
      res.setHeader("Content-Type", "text/html");
      res.end(
        [
          '<!doctype html><meta charset="utf-8"><script type="module">',
          "const post = (body) => fetch('/done', { method: 'POST', body: JSON.stringify(body) });",
          `try { const { run } = await import(${JSON.stringify(modulePath)}); post({ ok: true, ...(await run()) }); }`,
          "catch (e) { post({ ok: false, error: e?.stack || String(e) }); }",
          "</script>",
        ].join("\n"),
      );
      return;
    }
    const file = path.resolve(ROOT, `.${decodeURIComponent(pathname)}`);
    if (!file.startsWith(ROOT) || pathname.startsWith("/.") || !existsSync(file)) {
      res.writeHead(404);
      res.end();
      return;
    }
    res.setHeader("Content-Type", MIME[path.extname(file)] ?? "application/octet-stream");
    createReadStream(file).on("error", () => res.destroy()).pipe(res);
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const { port } = server.address();

  const cache = path.join(ROOT, ".cache");
  for (const dir of ["tmp", "browser-cache", "browser-config"]) await mkdir(path.join(cache, dir), { recursive: true });
  const profile = await mkdtemp(path.join(cache, "chrome-"));
  const env = {
    ...process.env,
    TMPDIR: path.join(cache, "tmp"),
    XDG_CACHE_HOME: path.join(cache, "browser-cache"),
    XDG_CONFIG_HOME: path.join(cache, "browser-config"),
  };
  delete env.DISPLAY;
  delete env.WAYLAND_DISPLAY;
  if (existsSync(NVIDIA_ICD)) env.VK_ICD_FILENAMES = NVIDIA_ICD;

  const proc = spawn(
    chrome,
    [...CHROMIUM_FLAGS, "--no-first-run", "--no-default-browser-check", "--disable-background-networking", "--disable-component-update", "--disable-sync", `--user-data-dir=${profile}`, `http://127.0.0.1:${port}/`],
    { env, stdio: ["ignore", "ignore", "pipe"] },
  );
  proc.stderr.on("data", (d) => (stderr = (stderr + d).slice(-8000)));
  proc.on("error", (error) => resolve({ ok: false, error: String(error) }));
  proc.on("exit", (code, signal) => resolve({ ok: false, error: `Chromium exited early (${code} ${signal}): ${stderr}` }));
  const timer = setTimeout(() => resolve({ ok: false, error: `timed out after ${timeoutMs} ms: ${stderr}` }), timeoutMs);
  try {
    return await done;
  } finally {
    clearTimeout(timer);
    if (proc.exitCode === null && proc.signalCode === null) {
      const closed = new Promise((r) => proc.once("close", r));
      proc.kill("SIGKILL");
      await closed;
    }
    server.closeAllConnections();
    await new Promise((r) => server.close(r));
    await rm(profile, { recursive: true, force: true });
  }
}
