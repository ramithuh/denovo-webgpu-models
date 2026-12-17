import assert from 'node:assert/strict';
import { test } from 'node:test';

import { scanSource } from '../../scripts/check-no-node-builtins.mjs';

const rules = (source) => scanSource(source).map((v) => v.rule);

test('flags every forbidden construct', () => {
  const cases = {
    "import fs from 'node:fs';": /node:/,
    "import { readFile } from 'fs/promises';": /built-in 'fs\/promises'/,
    'import path from "path";': /built-in 'path'/,
    "import 'crypto';": /built-in 'crypto'/,
    "export { x } from 'os';": /built-in 'os'/,
    "const u = await import('url');": /built-in 'url'/,
    "const m = 'node:worker_threads';": /node:/,
    "const fs = require('./x.js');": /require\(/,
    'const e = process.env.HOME;': /process\./,
    "if (typeof process?.versions === 'object') {}": /process\./,
    'const b = Buffer.from([1]);': /Buffer/,
    'const p = globalThis.process;': /globalThis/,
    'const d = __dirname;': /__dirname/,
    'const f = __filename;': /__filename/,
    'const t = `${Buffer.byteLength(s)}`;': /Buffer/,
  };
  for (const [source, expected] of Object.entries(cases)) {
    const found = rules(source);
    assert.ok(found.some((rule) => expected.test(rule)), `${source} -> ${JSON.stringify(found)}`);
  }
});

test('accepts browser-safe code', () => {
  const clean = [
    "import { loadManifest } from './weights/manifest.js';",
    "import x from '../util/hex.js';",
    'const a = new ArrayBuffer(8); const g = /** @type {GPUBuffer} */ (device.createBuffer(d));',
    'const digest = await crypto.subtle.digest("SHA-256", bytes);',
    "// process.exit(1) and require('fs') in a comment",
    "/* Buffer, __dirname */ const s = 'process.env and Buffer in a string';",
    'const wgsl = `var<storage, read> buffer: array<u32>; // Buffer process. ${n}`;',
    'const obj = { process: {} }; obj.process.x = obj.Buffer; const n = gpu.maxBufferSize;',
    'const re = /["\']process\\./; const half = a / b / c;',
    "const path = '/weights/manifest.json'; const url = new URL('fs', base);",
  ];
  for (const source of clean) assert.deepEqual(scanSource(source), [], source);
});

test('reports the right line', () => {
  const found = scanSource("const a = 1;\n/* two\nlines */\nconst b = `x\n${1}`;\nprocess.exit(0);\n");
  assert.deepEqual(found.map((v) => v.line), [6]);
});
