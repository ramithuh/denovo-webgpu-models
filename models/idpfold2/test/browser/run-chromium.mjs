#!/usr/bin/env node
// Hardware WebGPU parity run (port plan section 7.4): serves the repository, opens
// test/browser/harness.html in headless Chromium on the real GPU, and writes the page's report
// to /tmp/idpfold2_webgpu_results.json. Exits non-zero on any failed gate.
//
// The GPU is shared, so this must run under the machine-wide lock:
//
//   flock /tmp/denovo-webgpu-gpu.lock node test/browser/run-chromium.mjs      (= npm run test:browser)
//
// The script does not take the lock itself (it would deadlock under the command above); it
// refuses to start unless somebody holds it.
//
// Environment: CHROMIUM (executable), IDPFOLD2_RESULTS (report path),
// IDPFOLD2_BROWSER_TIMEOUT_S (default 3600).

import { spawn, spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { startServer } from '../../scripts/serve.mjs';

const LOCK = '/tmp/denovo-webgpu-gpu.lock';
const RESULTS = process.env.IDPFOLD2_RESULTS ?? '/tmp/idpfold2_webgpu_results.json';
const CHROMIUM = process.env.CHROMIUM ??
  join(process.env.HOME ?? '', '.cache/ms-playwright/chromium-1243/chrome-linux-arm64/chrome');
const TIMEOUT_S = Number(process.env.IDPFOLD2_BROWSER_TIMEOUT_S ?? 3600);
// Vulkan on the hardware adapter; never SwiftShader / llvmpipe.
const FLAGS = [
  '--headless=new', '--no-sandbox', '--enable-unsafe-webgpu', '--ignore-gpu-blocklist',
  '--enable-features=Vulkan', '--use-angle=vulkan', '--use-vulkan=native', '--disable-vulkan-surface',
];

function fail(message) {
  console.error(`run-chromium: ${message}`);
  process.exit(2);
}

// `flock -n` succeeding means nobody holds the lock, i.e. we were not started under it.
const probe = spawnSync('flock', ['-n', LOCK, 'true']);
if (probe.error) fail(`cannot run flock: ${probe.error.message}`);
if (probe.status === 0) fail(`the GPU lock is not held. Run: flock ${LOCK} node test/browser/run-chromium.mjs`);
if (!existsSync(CHROMIUM)) fail(`Chromium not found at ${CHROMIUM} (set CHROMIUM)`);

let finish;
const finished = new Promise((done) => { finish = done; });
const server = await startServer({
  onPost(name, body) {
    if (name === 'log') console.log(body);
    else if (name === 'result') finish(JSON.parse(body));
  },
});
const profile = await mkdtemp(join(tmpdir(), 'idpfold2-webgpu-chromium-'));
const url = `${server.origin}/test/browser/harness.html`;
console.log(`run-chromium: ${CHROMIUM}\nrun-chromium: ${FLAGS.join(' ')}\nrun-chromium: ${url}`);
const chrome = spawn(CHROMIUM, [...FLAGS, `--user-data-dir=${profile}`, '--no-first-run', url], {
  stdio: ['ignore', 'ignore', 'pipe'],
});
let stderrTail = '';
chrome.stderr.on('data', (chunk) => { stderrTail = (stderrTail + chunk).slice(-4000); });
const exited = new Promise((done) => chrome.once('exit', (code, signal) => done({ exited: true, code, signal })));
const timer = new Promise((done) => setTimeout(() => done({ timeout: true }), TIMEOUT_S * 1000).unref());

const outcome = await Promise.race([finished, exited, timer]);
chrome.kill('SIGTERM');
await Promise.race([exited, new Promise((done) => setTimeout(done, 5000))]);
if (chrome.exitCode === null && chrome.signalCode === null) chrome.kill('SIGKILL');
await server.close();
await rm(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }).catch(() => {});

let report;
if (outcome.exited) {
  report = { ok: false, failures: [`Chromium exited before reporting (code ${outcome.code}, signal ${outcome.signal})`], stderr: stderrTail };
} else if (outcome.timeout) {
  report = { ok: false, failures: [`no report after ${TIMEOUT_S} s`], stderr: stderrTail };
} else {
  report = outcome;
  // The page gates this too; the runner does not take its word for it.
  if (report.adapter?.isFallbackAdapter !== false) {
    report.ok = false;
    report.failures = [...(report.failures ?? []), `adapter.isFallbackAdapter is ${report.adapter?.isFallbackAdapter}, not false: refusing a software adapter`];
  }
}
report.runner = { chromium: CHROMIUM, flags: FLAGS, lock: LOCK };
await writeFile(RESULTS, `${JSON.stringify(report, null, 1)}\n`);

const gates = report.gates ?? [];
console.log(`\nrun-chromium: report written to ${RESULTS}`);
if (report.adapter) {
  console.log(`run-chromium: adapter vendor '${report.adapter.vendor}', architecture '${report.adapter.architecture}', ` +
    `isFallbackAdapter ${report.adapter.isFallbackAdapter}`);
}
console.log(`run-chromium: ${gates.filter((g) => g.pass).length}/${gates.length} gates passed, ${report.failures?.length ?? 0} failure(s)`);
for (const failure of report.failures ?? []) console.error(`  FAIL ${failure}`);
if (!report.ok && report.stderr) console.error(report.stderr);
process.exit(report.ok ? 0 : 1);
