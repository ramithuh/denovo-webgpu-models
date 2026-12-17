// Hardware WebGPU parity harness (port plan section 7.4). Runs in the page; every number is
// measured against the PyTorch fixtures in test/fixtures and posted to the runner
// (test/browser/run-chromium.mjs), which writes the JSON report and sets the exit code.
//
// Sections: adapter, kernels (+ pipeline-cache specialization), ESM-2, VRAM release,
// IDPFold2 single step, IDPFold2 200-step trajectories, end-to-end pipeline.

import {
  Esm2Gpu, IdpFold2Gpu, PACKED_4X8, createGpu, createIDPFold2, cosine, decodeRoute, encodeEsm2, loadWeights,
  math, maxAbsDiff, nmToAngstrom, parseSequence, readBuffer, relRms, rmsd, sampleGpu, workDone,
} from '../../src/index.js';
import { VecTable, createOp, encodeOps } from '../../src/gpu/kernel.js';
import { matmul, matmulSpec } from '../../src/gpu/kernels/matmul.wgsl.js';

const WEIGHTS = {
  esm2: new URL('../../weights/esm2-650m-int8/', import.meta.url).href,
  idpfold2: new URL('../../weights/idpfold2-int8/', import.meta.url).href,
};
const FIXTURES = new URL('../fixtures/', import.meta.url).href;

// Gates. relRMS is dimensionless, RMSD is unaligned C-alpha RMSD in angstrom.
const INT8_REL_RMS = 1e-4;
const FP32_STEP_REL_RMS = 0.015;
const SINGLE_STEPS = { abeta40: [0, 100, 199], homodimer: [0], '4mvl': [0] };
const TRAJECTORY_RMSD = {
  abeta40: { int8: 0.005, fp32: 0.10 },
  homodimer: { int8: 0.005, fp32: 0.30 },
  '4mvl': { int8: 0.01, fp32: 0.20 },
};
const END_TO_END_RMSD_INT8 = 0.005;
const ESM2_CASES = [['abeta40', 0], ['4mvl', 0]];
const END_TO_END_CASES = ['abeta40', 'homodimer'];
const NUM_LAYERS = 10;

const report = {
  ok: false,
  startedAt: new Date().toISOString(),
  userAgent: navigator.userAgent,
  gates: [],
  failures: [],
  gpuErrors: [],
};
let section = 'setup';

const logElement = document.getElementById('log');
async function post(name, body) {
  try {
    await fetch(`/__harness/${name}`, { method: 'POST', body });
  } catch { /* the page also works without the runner */ }
}
function log(message, cls = '') {
  const line = document.createElement('div');
  line.textContent = message;
  if (cls) line.className = cls;
  logElement.append(line);
  post('log', message);
}

/** Records one gate: `value` must satisfy `op` against `limit`. */
function gate(name, value, limit, op = '<=') {
  let pass;
  if (op === '<=') pass = typeof value === 'number' && value <= limit;
  else if (op === '>=') pass = typeof value === 'number' && value >= limit;
  else pass = value === limit;
  const entry = { section, name, value, op, limit, pass };
  report.gates.push(entry);
  if (!pass) report.failures.push(`${section}: ${name} = ${value} (needs ${op} ${limit})`);
  const shown = typeof value === 'number' && !Number.isInteger(value) ? value.toExponential(3) : String(value);
  log(`  ${pass ? 'PASS' : 'FAIL'}  ${name}: ${shown} ${op} ${limit}`, pass ? 'pass' : 'fail');
  return pass;
}

const TYPES = { float32: Float32Array, int32: Int32Array, uint8: Uint8Array };
const fixtures = new Map();
/** Opens `<stem>.json` + `<stem>.bin`, as test/node/helpers.mjs does. */
function loadFixture(stem) {
  if (!fixtures.has(stem)) {
    fixtures.set(stem, (async () => {
      const meta = await (await fetch(`${FIXTURES}${stem}.json`)).json();
      const buffer = await (await fetch(`${FIXTURES}${meta.bin.file}`)).arrayBuffer();
      if (buffer.byteLength !== meta.bin.bytes) throw new Error(`${stem}: fixture is ${buffer.byteLength} bytes, expected ${meta.bin.bytes}`);
      const byName = new Map(meta.arrays.map((a) => [a.name, a]));
      return {
        meta,
        has: (name) => byName.has(name),
        get(name) {
          const a = byName.get(name);
          if (!a) throw new Error(`${stem}: no fixture array '${name}'`);
          const Type = TYPES[a.dtype];
          return new Type(buffer, a.offset, a.bytes / Type.BYTES_PER_ELEMENT);
        },
      };
    })());
  }
  return fixtures.get(stem);
}
const stepName = (step, name) => `step${String(step).padStart(3, '0')}.${name}`;

const countNonFinite = (a) => {
  let n = 0;
  for (let i = 0; i < a.length; i++) if (!Number.isFinite(a[i])) n += 1;
  return n;
};

/** Smallest per-row cosine between two [rows, dim] arrays. */
function minRowCosine(a, b, dim) {
  let min = Infinity;
  for (let o = 0; o < a.length; o += dim) min = Math.min(min, cosine(a.subarray(o, o + dim), b.subarray(o, o + dim)));
  return min;
}

/** Radius of gyration and consecutive C-alpha distances (chain breaks skipped) of [L, 3] angstrom coordinates. */
function structureStats(coords, chain) {
  const L = coords.length / 3;
  const mean = [0, 0, 0];
  for (let i = 0; i < L; i++) for (let a = 0; a < 3; a++) mean[a] += coords[3 * i + a] / L;
  let sq = 0;
  for (let i = 0; i < L; i++) for (let a = 0; a < 3; a++) sq += (coords[3 * i + a] - mean[a]) ** 2;
  const bonds = [];
  for (let i = 0; i + 1 < L; i++) {
    if (chain[i] !== chain[i + 1]) continue;
    bonds.push(Math.hypot(coords[3 * i + 3] - coords[3 * i], coords[3 * i + 4] - coords[3 * i + 1], coords[3 * i + 5] - coords[3 * i + 2]));
  }
  return {
    rgAngstrom: Math.sqrt(sq / L),
    caCaMean: bonds.reduce((s, d) => s + d, 0) / bonds.length,
    caCaMin: Math.min(...bonds),
    caCaMax: Math.max(...bonds),
    nBonds: bonds.length,
    nonFinite: countNonFinite(coords),
  };
}

// --- adapter -------------------------------------------------------------------------------------

async function adapterSection(gpu) {
  section = 'adapter';
  log('[adapter]');
  report.adapter = {
    ...gpu.info,
    isFallbackAdapter: gpu.isFallbackAdapter,
    wgslLanguageFeatures: gpu.wgslFeatures,
    hasPacked4x8: gpu.hasPacked4x8,
    unpack: gpu.unpack,
    limits: gpu.limits,
  };
  log(`  vendor '${gpu.info.vendor}', architecture '${gpu.info.architecture}', device '${gpu.info.device}', ` +
    `description '${gpu.info.description}'`);
  gate('isFallbackAdapter', gpu.isFallbackAdapter, false, '===');
  gate(`wgslLanguageFeatures has ${PACKED_4X8}`, gpu.hasPacked4x8, true, '===');
  gate('int8 decode path', gpu.unpack, 'builtin', '===');
}

// --- kernels -------------------------------------------------------------------------------------

/** Deterministic integers in [lo, hi]. */
function lcg(seed) {
  let s = seed >>> 0;
  return (lo, hi) => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return lo + (s >>> 8) % (hi - lo + 1);
  };
}

/** binary16 bits of a value that is exactly representable as a normal half (or 0). */
function halfBits(v) {
  if (v === 0) return 0;
  const u = new Uint32Array(new Float32Array([v]).buffer)[0];
  return ((u >>> 16) & 0x8000) | ((((u >>> 23) & 0xff) - 112) << 10) | ((u >>> 13) & 0x3ff);
}

/** Runs one matmul on the GPU and in float64 JS; returns { got, want, pipeline }. */
async function matmulCase(gpu, { fmt, unpack, K, R, M, act = 'none', seed }) {
  const rand = lcg(seed);
  const q = Array.from({ length: R * K }, () => rand(-127, 127));
  const x = Float32Array.from({ length: M * K }, () => rand(-2000, 2000) / 1000);
  const scale = Float32Array.from({ length: R }, () => rand(1, 400) / 20000);
  const bias = Float32Array.from({ length: R }, () => rand(-500, 500) / 1000);
  let weights;
  let dense; // the real-valued matrix, before the row scale
  if (fmt === 'i8x4') {
    weights = Int8Array.from(q);
    dense = q;
  } else {
    dense = q.map((v) => v / 64);
    weights = fmt === 'f32' ? Float32Array.from(dense) : new Uint32Array(Uint16Array.from(dense.map(halfBits)).buffer);
  }
  const rowScale = (r) => (fmt === 'i8x4' ? scale[r] : 1);

  const scope = gpu.buffers.scope('harness.matmul');
  try {
    const vt = new VecTable();
    const sOff = vt.add(scale);
    const bOff = vt.add(bias);
    const Y = scope.storage(4 * M * R, 'Y');
    const spec = matmulSpec({
      label: `selftest.${fmt}`, fmt, K, R, M, X: scope.upload(x, 'X'), W: scope.upload(weights, 'W'),
      V: scope.upload(vt.build(), 'V'), Y, bias: true, act, params: { s_off4: sOff, b_off4: bOff },
    });
    if (unpack) spec.defines.UNPACK = unpack;
    const op = createOp(gpu, scope, matmul, spec);
    const encoder = gpu.device.createCommandEncoder();
    encodeOps(encoder, [op]);
    gpu.device.queue.submit([encoder.finish()]);
    const got = await readBuffer(gpu.buffers, Y, 4 * M * R);
    const want = new Float64Array(M * R);
    for (let m = 0; m < M; m++) {
      for (let r = 0; r < R; r++) {
        let acc = 0;
        for (let k = 0; k < K; k++) acc += dense[r * K + k] * x[m * K + k];
        const y = rowScale(r) * acc + bias[r];
        want[m * R + r] = act === 'gelu_erf' ? math.gelu(y) : y;
      }
    }
    return { got, want, pipeline: op.pipeline };
  } finally {
    scope.destroyAll();
  }
}

async function kernelSection(gpu) {
  section = 'kernels';
  log('[kernels]');
  const out = {};
  const cases = [
    ['matmul i8x4 unpack4xI8', { fmt: 'i8x4', unpack: 'builtin', K: 24, R: 12, M: 5 }],
    ['matmul i8x4 shift decode', { fmt: 'i8x4', unpack: 'shift', K: 24, R: 12, M: 5 }],
    ['matmul f16x2', { fmt: 'f16x2', unpack: null, K: 24, R: 12, M: 5 }],
    ['matmul f32', { fmt: 'f32', unpack: null, K: 24, R: 12, M: 5 }],
    ['matmul i8x4 + gelu_erf', { fmt: 'i8x4', unpack: 'builtin', K: 16, R: 64, M: 9, act: 'gelu_erf' }],
  ];
  for (const [name, spec] of cases) {
    const { got, want } = await matmulCase(gpu, { ...spec, seed: 7 });
    out[name] = { relRms: relRms(got, want), maxAbsDiff: maxAbsDiff(got, want) };
    gate(`${name} relRMS vs JS`, out[name].relRms, 2e-6);
  }

  // erf itself over a dense grid, through gelu_erf(x) with an identity weight
  {
    const scope = gpu.buffers.scope('harness.erf');
    const K = 8;
    const M = 2048;
    const x = Float32Array.from({ length: M * K }, (_, i) => -8 + (16 * i) / (M * K - 1));
    const identity = new Float32Array(K * K);
    for (let k = 0; k < K; k++) identity[k * K + k] = 1;
    const Y = scope.storage(4 * M * K, 'Y');
    const op = createOp(gpu, scope, matmul, matmulSpec({
      label: 'selftest.erf', fmt: 'f32', K, R: K, M, X: scope.upload(x, 'X'), W: scope.upload(identity, 'W'), Y, act: 'gelu_erf',
    }));
    const encoder = gpu.device.createCommandEncoder();
    encodeOps(encoder, [op]);
    gpu.device.queue.submit([encoder.finish()]);
    const got = await readBuffer(gpu.buffers, Y, 4 * M * K);
    scope.destroyAll();
    const want = Float64Array.from(x, (v) => math.gelu(v));
    out.erf = { maxAbsDiff: maxAbsDiff(got, want), points: x.length };
    gate('gelu_erf max abs diff vs JS erf, 16384 points in [-8, 8]', out.erf.maxAbsDiff, 2e-6);
  }

  // Pipeline cache: K4 and R are override constants, so two shapes of one kernel must get two
  // pipelines (and both must compute their own shape), while a repeat must be a cache hit.
  {
    const cache = gpu.pipelines;
    const before = { size: cache.size, hits: cache.hits };
    const a = await matmulCase(gpu, { fmt: 'i8x4', unpack: 'builtin', K: 40, R: 8, M: 3, seed: 11 });
    const b = await matmulCase(gpu, { fmt: 'i8x4', unpack: 'builtin', K: 8, R: 40, M: 3, seed: 12 });
    const afterTwo = { size: cache.size, hits: cache.hits };
    const again = await matmulCase(gpu, { fmt: 'i8x4', unpack: 'builtin', K: 40, R: 8, M: 3, seed: 11 });
    const keys = cache.keys().filter((k) => k.startsWith('matmul|') && (k.includes('"K4":10,"R":8') || k.includes('"K4":2,"R":40')));
    out.pipelineCache = {
      newPipelines: afterTwo.size - before.size,
      distinctPipelines: a.pipeline !== b.pipeline,
      repeatIsSameObject: again.pipeline === a.pipeline,
      repeatHits: cache.hits - afterTwo.hits,
      keys,
      relRmsA: relRms(a.got, a.want),
      relRmsB: relRms(b.got, b.want),
    };
    gate('pipeline cache: two override sets -> new pipelines', out.pipelineCache.newPipelines, 2, '===');
    gate('pipeline cache: distinct pipeline objects', out.pipelineCache.distinctPipelines, true, '===');
    gate('pipeline cache: keys carry the specialization constants', keys.length, 2, '===');
    gate('pipeline cache: repeat is a hit on the same pipeline', out.pipelineCache.repeatIsSameObject && out.pipelineCache.repeatHits === 1, true, '===');
    gate('pipeline cache: K4=10,R=8 result relRMS', out.pipelineCache.relRmsA, 2e-6);
    gate('pipeline cache: K4=2,R=40 result relRMS', out.pipelineCache.relRmsB, 2e-6);
  }
  report.kernels = out;
}

// --- ESM-2 ---------------------------------------------------------------------------------------

async function esm2Section(gpu) {
  section = 'esm2';
  log('[esm2] loading weights');
  const out = { cases: {} };
  const live0 = gpu.buffers.liveBytes;
  gpu.buffers.resetPeak();
  let t = performance.now();
  let store = await loadWeights(WEIGHTS.esm2);
  out.fetchMs = performance.now() - t;
  t = performance.now();
  const model = new Esm2Gpu(gpu, store);
  await workDone(gpu);
  out.uploadMs = performance.now() - t;
  out.binding = { total: model.bindingReport.total, bound: model.bindingReport.bound, orphans: model.bindingReport.orphans.length, doubleBinds: model.bindingReport.doubleBinds.length };
  out.weightBytes = model.weightBytes;
  store = null;
  gate('tensors bound exactly once', out.binding.bound === out.binding.total && out.binding.doubleBinds === 0, true, '===');
  log(`  ${out.binding.bound}/${out.binding.total} tensors, ${(out.weightBytes / 2 ** 20).toFixed(1)} MiB of weights on the GPU`);

  const D = model.dim;
  for (const [stem, chain] of ESM2_CASES) {
    const name = `${stem}.chain${chain}`;
    const [int8, fp32] = await Promise.all([loadFixture(`${stem}.int8`), loadFixture(`${stem}.fp32`)]);
    const sequence = int8.meta.chains[chain];
    const tokens = encodeEsm2(sequence);
    const r = {
      length: sequence.length,
      tokensMatch: tokens.length === int8.get(`esm.chain${chain}.tokens`).length &&
        tokens.every((v, i) => v === int8.get(`esm.chain${chain}.tokens`)[i]),
    };
    const first = await model.forward(tokens, { taps: ['h1', 'h17', 'h33_pre_ln'] });
    const warm = await model.forward(tokens);
    r.firstMs = first.ms;
    r.latencyMs = warm.ms;
    r.nonFinite = countNonFinite(first.hidden);
    r.int8 = {};
    for (const tap of ['h1', 'h17', 'h33_pre_ln', 'h33']) {
      const got = tap === 'h33' ? first.hidden : first.taps[tap];
      const want = int8.get(`esm.chain${chain}.${tap}`);
      r.int8[tap] = { relRms: relRms(got, want), minTokenCosine: minRowCosine(got, want, D) };
    }
    const plm = first.hidden.subarray(D, (tokens.length - 1) * D);
    const wantPlm = int8.get(`esm.chain${chain}.plm_emb`);
    const wantFp32 = fp32.get(`esm.chain${chain}.plm_emb`);
    r.int8.plmEmb = { relRms: relRms(plm, wantPlm), cosine: cosine(plm, wantPlm), minResidueCosine: minRowCosine(plm, wantPlm, D) };
    r.fp32 = { plmEmb: { relRms: relRms(plm, wantFp32), cosine: cosine(plm, wantFp32), minResidueCosine: minRowCosine(plm, wantFp32, D) } };
    r.repeatMaxAbsDiff = maxAbsDiff(first.hidden, warm.hidden);
    out.cases[name] = r;

    log(`  ${name} (L = ${r.length}): ${r.latencyMs.toFixed(0)} ms warm, ${r.firstMs.toFixed(0)} ms first; vs FP32 relRMS ` +
      `${r.fp32.plmEmb.relRms.toExponential(2)}, cosine ${r.fp32.plmEmb.cosine.toFixed(6)}`);
    gate(`${name} tokens match`, r.tokensMatch, true, '===');
    gate(`${name} non-finite values`, r.nonFinite, 0, '===');
    for (const tap of ['h1', 'h17', 'h33_pre_ln', 'h33']) gate(`${name} ${tap} relRMS vs PyTorch INT8`, r.int8[tap].relRms, INT8_REL_RMS);
    gate(`${name} plm_emb relRMS vs PyTorch INT8`, r.int8.plmEmb.relRms, INT8_REL_RMS);
    gate(`${name} plm_emb 1 - cosine vs PyTorch INT8`, 1 - r.int8.plmEmb.cosine, INT8_REL_RMS);
  }
  out.peakBytes = gpu.buffers.peakBytes;
  out.liveBytesLoaded = gpu.buffers.liveBytes;
  log(`  VRAM: ${(out.liveBytesLoaded / 2 ** 20).toFixed(1)} MiB live, ${(out.peakBytes / 2 ** 20).toFixed(1)} MiB peak`);

  // sequential release: nothing of ESM-2 may stay on the GPU before IDPFold2 goes up
  section = 'vram-release';
  model.dispose();
  await workDone(gpu);
  report.vramRelease = { before: out.liveBytesLoaded, after: gpu.buffers.liveBytes, baseline: live0, liveBuffers: gpu.buffers.liveCount };
  gate('live GPU bytes after esm2.dispose()', gpu.buffers.liveBytes, 0, '===');
  gate('live GPU buffers after esm2.dispose()', gpu.buffers.liveCount, 0, '===');
  report.esm2 = out;
}

// --- IDPFold2 ------------------------------------------------------------------------------------

async function singleStep(model, ctx, fx, step, name) {
  const g = (n) => fx.get(stepName(step, n));
  const taps = ['c', 'dist_index'];
  for (let l = 0; l < NUM_LAYERS; l++) taps.push(`layer${l}.route`, `layer${l}.x_attn`, `layer${l}.x_out`);
  const t0 = performance.now();
  const r = await model.forwardStep(ctx, g('x_t'), step, { taps });
  const out = {
    ms: performance.now() - t0,
    coorsPred: { relRms: relRms(r.o, g('coors_pred')), maxAbsDiff: maxAbsDiff(r.o, g('coors_pred')) },
    xNext: { relRms: relRms(r.xNext, g('x_next')), maxAbsDiff: maxAbsDiff(r.xNext, g('x_next')) },
    nonFinite: r.nonFinite + countNonFinite(r.o),
    cRelRms: relRms(r.taps.c, g('c')),
  };
  // pair-table index against the fixture's distance bins and relative-position codes
  const bins = g('dist_bin');
  const rel = fx.get('rel_pos_code');
  let indexMismatches = 0;
  for (let i = 0; i < bins.length; i++) indexMismatches += r.taps.dist_index[i] !== bins[i] * 66 + rel[i];
  out.pairIndexMismatches = indexMismatches;

  let agree = 0;
  let total = 0;
  let worstXOut = 0;
  let worstXAttn = 0;
  let worstProbs = 0;
  let worstWeights = 0;
  for (let l = 0; l < NUM_LAYERS; l++) {
    const route = decodeRoute(r.taps[`layer${l}.route`]);
    const want = g(`layer${l}.router_top2`);
    for (let i = 0; i < want.length; i += 2) {
      total += 1;
      agree += route.top2[i] === want[i] && route.top2[i + 1] === want[i + 1]; // in order: the weights depend on it
    }
    worstProbs = Math.max(worstProbs, relRms(route.probs, g(`layer${l}.router_probs`)));
    worstWeights = Math.max(worstWeights, relRms(route.weights, g(`layer${l}.router_weights`)));
    worstXAttn = Math.max(worstXAttn, relRms(r.taps[`layer${l}.x_attn`], g(`layer${l}.x_attn`)));
    worstXOut = Math.max(worstXOut, relRms(r.taps[`layer${l}.x_out`], g(`layer${l}.x_out`)));
  }
  out.routerTop2 = { agree, total, agreement: agree / total };
  out.worstLayer = { xAttnRelRms: worstXAttn, xOutRelRms: worstXOut, routerProbsRelRms: worstProbs, routerWeightsRelRms: worstWeights };

  log(`  ${name}: coors_pred relRMS ${out.coorsPred.relRms.toExponential(2)}, max abs ${out.coorsPred.maxAbsDiff.toExponential(2)}; ` +
    `worst layer x_out ${worstXOut.toExponential(2)}; router top-2 ${agree}/${total}; pair index mismatches ${indexMismatches}`);
  gate(`${name} coors_pred relRMS vs PyTorch INT8`, out.coorsPred.relRms, INT8_REL_RMS);
  gate(`${name} x_next relRMS vs PyTorch INT8`, out.xNext.relRms, INT8_REL_RMS);
  gate(`${name} worst layer x_out relRMS vs PyTorch INT8`, worstXOut, INT8_REL_RMS);
  gate(`${name} router top-2 agreement`, out.routerTop2.agreement, 1, '===');
  gate(`${name} non-finite values`, out.nonFinite, 0, '===');
  return out;
}

async function idpfold2Section(gpu) {
  section = 'idpfold2';
  log('[idpfold2] loading weights');
  const out = { singleStep: {}, singleStepFp32: {}, trajectory: {} };
  gpu.buffers.resetPeak();
  let t = performance.now();
  let store = await loadWeights(WEIGHTS.idpfold2);
  out.fetchMs = performance.now() - t;
  t = performance.now();
  const model = new IdpFold2Gpu(gpu, store);
  await workDone(gpu);
  out.uploadMs = performance.now() - t;
  out.binding = { total: model.bindingReport.total, bound: model.bindingReport.bound, orphans: model.bindingReport.orphans.length, doubleBinds: model.bindingReport.doubleBinds.length };
  out.weightBytes = model.weightBytes;
  store = null;
  gate('tensors bound exactly once', out.binding.bound === out.binding.total && out.binding.doubleBinds === 0, true, '===');
  log(`  ${out.binding.bound}/${out.binding.total} tensors, ${(out.weightBytes / 2 ** 20).toFixed(1)} MiB of weights on the GPU`);

  for (const stem of Object.keys(SINGLE_STEPS)) {
    const [int8, fp32] = await Promise.all([loadFixture(`${stem}.int8`), loadFixture(`${stem}.fp32`)]);
    const seq = parseSequence(int8.meta.chains.join(':'));
    const L = seq.length;

    // single step from the fixture's own x_t
    section = 'idpfold2-single-step';
    const ctx = model.prepare(seq, int8.get('plm_emb'));
    out.sInitRelRms ??= {};
    out.sInitRelRms[stem] = relRms(ctx.sInit, int8.get('s_init'));
    for (const step of SINGLE_STEPS[stem]) {
      out.singleStep[`${stem}.step${step}`] = await singleStep(model, ctx, int8, step, `${stem} step ${step}`);
    }

    // INT8 weights on the FP32 run's own inputs: isolates the quantization error of one step
    const ctxFp32 = model.prepare(seq, fp32.get('plm_emb'));
    for (const step of SINGLE_STEPS[stem]) {
      const r = await model.forwardStep(ctxFp32, fp32.get(stepName(step, 'x_t')), step);
      const want = fp32.get(stepName(step, 'coors_pred'));
      const s = { relRms: relRms(r.o, want), maxAbsDiff: maxAbsDiff(r.o, want), nonFinite: r.nonFinite + countNonFinite(r.o) };
      out.singleStepFp32[`${stem}.step${step}`] = s;
      gate(`${stem} step ${step} coors_pred relRMS vs PyTorch FP32`, s.relRms, FP32_STEP_REL_RMS);
      gate(`${stem} step ${step} (FP32 inputs) non-finite values`, s.nonFinite, 0, '===');
    }
    ctxFp32.dispose();

    // full deterministic trajectory from the fixture's x0
    section = 'idpfold2-trajectory';
    gpu.buffers.resetPeak();
    const result = await sampleGpu(model, ctx, { x0: int8.get('x0') });
    const coords = nmToAngstrom(result.x);
    const tr = {
      length: L,
      steps: result.steps,
      rmsdInt8: 10 * rmsd(result.x, int8.get('final_nm')),
      rmsdFp32: 10 * rmsd(result.x, fp32.get('final_nm')),
      pytorchInt8VsFp32: 10 * rmsd(int8.get('final_nm'), fp32.get('final_nm')),
      ...structureStats(coords, seq.chain),
      nonFiniteSteps: result.nonFinite,
      totalMs: result.ms,
      msPerStep: result.ms / result.steps,
      peakBytes: gpu.buffers.peakBytes,
      pytorchInt8Stats: int8.meta.stats,
    };
    out.trajectory[stem] = tr;
    ctx.dispose();
    log(`  ${stem} (L = ${L}) ${tr.steps} steps: ${tr.totalMs.toFixed(0)} ms, ${tr.msPerStep.toFixed(2)} ms/step; ` +
      `Rg ${tr.rgAngstrom.toFixed(3)} A (PyTorch INT8 ${int8.meta.stats.rg_angstrom.toFixed(3)}); ` +
      `CA-CA ${tr.caCaMean.toFixed(3)} [${tr.caCaMin.toFixed(3)}, ${tr.caCaMax.toFixed(3)}] A; ` +
      `PyTorch INT8 vs FP32 ${tr.pytorchInt8VsFp32.toFixed(4)} A`);
    gate(`${stem} trajectory steps`, tr.steps, int8.meta.nsteps, '===');
    gate(`${stem} final RMSD vs PyTorch INT8 (A)`, tr.rmsdInt8, TRAJECTORY_RMSD[stem].int8);
    gate(`${stem} final RMSD vs PyTorch FP32 (A)`, tr.rmsdFp32, TRAJECTORY_RMSD[stem].fp32);
    gate(`${stem} NaN / Inf in trajectory`, tr.nonFiniteSteps + tr.nonFinite, 0, '===');
  }

  section = 'idpfold2';
  model.dispose();
  await workDone(gpu);
  out.liveBytesAfterDispose = gpu.buffers.liveBytes;
  gate('live GPU bytes after idpfold2.dispose()', gpu.buffers.liveBytes, 0, '===');
  report.idpfold2 = out;
}

// --- end to end ----------------------------------------------------------------------------------

async function endToEndSection(gpu) {
  section = 'end-to-end';
  log('[end-to-end] sequence -> GPU ESM-2 -> dispose -> GPU IDPFold2 (200 steps) -> PDB');
  const out = {};
  for (const stem of END_TO_END_CASES) {
    const [int8, fp32] = await Promise.all([loadFixture(`${stem}.int8`), loadFixture(`${stem}.fp32`)]);
    const sequence = int8.meta.chains.join(':');
    // a fresh pipeline per case: weights are fetched, verified and uploaded again
    const pipeline = await createIDPFold2({ weights: WEIGHTS, gpu });
    const t0 = performance.now();
    const r = await pipeline.run(sequence, { x0: int8.get('x0') });
    const totalMs = performance.now() - t0;
    pipeline.dispose();
    await workDone(gpu);
    const atoms = r.pdb.split('\n').filter((line) => line.startsWith('ATOM')).length;
    const e = {
      length: r.seq.length,
      steps: r.steps,
      rmsdInt8: 10 * rmsd(r.coordsNm, int8.get('final_nm')),
      rmsdFp32: 10 * rmsd(r.coordsNm, fp32.get('final_nm')),
      plmEmbRelRmsInt8: relRms(r.plmEmb, int8.get('plm_emb')),
      ...structureStats(r.coords, r.seq.chain),
      nonFiniteSteps: r.nonFinite,
      pdbAtoms: atoms,
      totalMs,
      timings: r.timings,
      vram: r.vram,
      liveBytesAfterDispose: gpu.buffers.liveBytes,
    };
    out[stem] = e;
    log(`  ${stem} (L = ${e.length}): ${e.totalMs.toFixed(0)} ms end to end (ESM-2 ${r.timings.esm2Ms.toFixed(0)} ms, sampling ` +
      `${r.timings.samplingMs.toFixed(0)} ms, weights ${(r.timings.esm2LoadMs + r.timings.idpfold2LoadMs).toFixed(0)} ms); ` +
      `peak VRAM ${(r.vram.peakBytes / 2 ** 20).toFixed(1)} MiB; Rg ${e.rgAngstrom.toFixed(3)} A; ` +
      `CA-CA ${e.caCaMean.toFixed(3)} [${e.caCaMin.toFixed(3)}, ${e.caCaMax.toFixed(3)}] A; vs FP32 ${e.rmsdFp32.toFixed(4)} A`);
    gate(`${stem} end-to-end RMSD vs PyTorch INT8 (A)`, e.rmsdInt8, END_TO_END_RMSD_INT8);
    gate(`${stem} end-to-end RMSD vs PyTorch FP32 (A)`, e.rmsdFp32, TRAJECTORY_RMSD[stem].fp32);
    gate(`${stem} end-to-end NaN / Inf`, e.nonFiniteSteps + e.nonFinite, 0, '===');
    gate(`${stem} PDB atoms`, atoms, e.length, '===');
    gate(`${stem} ESM-2 released before IDPFold2 (live bytes)`, r.vram.afterEsm2DisposeBytes, 0, '===');
    gate(`${stem} live GPU bytes after pipeline.dispose()`, e.liveBytesAfterDispose, 0, '===');
  }
  report.endToEnd = out;
}

// --- main ----------------------------------------------------------------------------------------

async function main() {
  const t0 = performance.now();
  let gpu = null;
  try {
    gpu = await createGpu();
    gpu.device.addEventListener('uncapturederror', (event) => {
      const message = event.error?.message ?? String(event.error);
      if (report.gpuErrors.length < 20) report.gpuErrors.push(message);
      log(`GPU error: ${message}`, 'fail');
    });
    gpu.lost.then((info) => {
      report.deviceLost = { reason: info.reason, message: info.message };
      log(`device lost: ${info.reason} ${info.message}`, 'fail');
    });
    await adapterSection(gpu);
    await kernelSection(gpu);
    await esm2Section(gpu);
    await idpfold2Section(gpu);
    await endToEndSection(gpu);

    section = 'gpu-errors';
    report.compilationErrors = await gpu.pipelines.compilationErrors();
    report.pipelines = { compiled: gpu.pipelines.size, hits: gpu.pipelines.hits, misses: gpu.pipelines.misses };
    report.buffers = gpu.buffers.stats();
    gate('shader compilation errors', report.compilationErrors.length, 0, '===');
    gate('uncaptured GPU errors', report.gpuErrors.length, 0, '===');
    gate('device lost', report.deviceLost === undefined, true, '===');
  } catch (err) {
    report.error = { message: String(err?.message ?? err), stack: String(err?.stack ?? ''), section };
    report.failures.push(`${section}: threw ${report.error.message}`);
    log(`ERROR in ${section}: ${report.error.stack || report.error.message}`, 'fail');
    try {
      report.compilationErrors = await gpu?.pipelines.compilationErrors();
    } catch { /* keep the original error */ }
  }
  report.totalMs = performance.now() - t0;
  report.finishedAt = new Date().toISOString();
  report.passed = report.gates.filter((g) => g.pass).length;
  report.failed = report.failures.length;
  report.ok = report.failed === 0 && report.gates.length > 0;
  log(`${report.ok ? 'ALL GATES PASSED' : 'FAILED'}: ${report.passed}/${report.gates.length} gates, ${report.failed} failure(s), ` +
    `${(report.totalMs / 1000).toFixed(1)} s`, report.ok ? 'pass' : 'fail');
  await post('result', JSON.stringify(report));
}

main();
