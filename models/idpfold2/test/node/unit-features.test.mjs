// Weight-free unit tests: sequence parsing, tokenizer, distance bins, relative-position codes,
// schedules, embeddings and the flow-matching update.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { CLS_IDX, EOS_IDX, ESM2_ALPHABET, encode } from '../../src/esm2/tokenizer.js';
import {
  DIFF_CHAIN_CODE, DIST_BINS, PAIR_TABLE_ROWS, REGISTER_PAIR_ROW, REL_CODES,
  bucketize, distBinLimits, distanceBins, indexEmbedding, pairTableIndex, relPosCodes,
} from '../../src/idpfold2/features.js';
import {
  getGt, getSchedule, linspaceF32, logScheduleClosedForm, numSteps, timeEmbedding,
} from '../../src/idpfold2/schedule.js';
import { RESTYPES, parseSequence } from '../../src/io/sequence.js';
import { center, predictCleanAndV, sampleReference, simulationStep, xtDot } from '../../src/reference/flow-ref.js';
import { createRng } from '../../src/util/rng.js';

const { fround } = Math;

test('parseSequence: monomer', () => {
  const s = parseSequence(' daefr\nHDS ');
  assert.deepEqual(s.chains, ['DAEFRHDS']);
  assert.equal(s.multimer, false);
  assert.equal(s.length, 8);
  assert.deepEqual([...s.aa], [...'DAEFRHDS'].map((c) => RESTYPES.indexOf(c)));
  assert.deepEqual([...s.chain], Array(8).fill(1));
  assert.deepEqual([...s.ridx], [0, 1, 2, 3, 4, 5, 6, 7]);
  assert.deepEqual([...s.brk], Array(8).fill(0));
});

test('parseSequence: multimer chain numbers, per-chain indices and break flags', () => {
  const s = parseSequence('ACD:EF:G');
  assert.equal(s.multimer, true);
  assert.deepEqual(s.chainLengths, [3, 2, 1]);
  assert.deepEqual([...s.chain], [1, 1, 1, 2, 2, 3]);
  assert.deepEqual([...s.ridx], [0, 1, 2, 0, 1, 0]);
  assert.deepEqual([...s.brk], [0, 0, 1, 0, 1, 0]);
});

test('parseSequence: rejects non-canonical residues and empty chains', () => {
  for (const bad of ['ACX', 'ACB', 'A-C', 'AC*', 'ACU', 'A1C']) {
    assert.throws(() => parseSequence(bad), /unsupported residue/, bad);
  }
  assert.throws(() => parseSequence(''), /empty/);
  assert.throws(() => parseSequence('   '), /empty/);
  assert.throws(() => parseSequence('AC::DE'), /empty chain/);
  assert.throws(() => parseSequence('AC:'), /empty chain/);
  assert.throws(() => parseSequence(null), TypeError);
});

test('ESM-2 tokenizer', () => {
  assert.equal(ESM2_ALPHABET.length, 33);
  assert.deepEqual([...encode('LAGV')], [CLS_IDX, 4, 5, 6, 7, EOS_IDX]);
  assert.deepEqual([...encode('C')], [0, 23, 2]);
  assert.deepEqual([...encode('')], [0, 2]);
  assert.throws(() => encode('AXA'), /unsupported residue 'X' at position 2/);
  assert.throws(() => encode('a'), /unsupported residue/);
});

test('bucketize: torch.bucketize(right=False) edge cases', () => {
  const limits = distBinLimits();
  assert.equal(limits.length, DIST_BINS - 1);
  assert.equal(limits[0], fround(0.1));
  assert.equal(limits[62], 3);
  for (let i = 1; i < limits.length; i++) assert.ok(limits[i] > limits[i - 1]);

  assert.equal(bucketize(0, limits), 0);
  assert.equal(bucketize(-1, limits), 0);
  assert.equal(bucketize(limits[0], limits), 0); // on a limit: the lower bin
  assert.equal(bucketize(fround(0.1) + 1e-9, limits), 1);
  for (const k of [1, 5, 31, 62]) {
    assert.equal(bucketize(limits[k], limits), k, `on limit ${k}`);
    assert.equal(bucketize(limits[k] - 1e-7, limits), k);
    assert.equal(bucketize(limits[k] + 1e-7, limits), k + 1);
  }
  assert.equal(bucketize(3, limits), 62);
  assert.equal(bucketize(3.0000002, limits), 63);
  assert.equal(bucketize(1e9, limits), 63);
  assert.equal(bucketize(Infinity, limits), 63);

  // against a linear scan
  const rng = createRng(3);
  for (let n = 0; n < 2000; n++) {
    const v = fround(rng.uniform() * 3.4);
    let want = 0;
    while (want < limits.length && limits[want] < v) want++;
    assert.equal(bucketize(v, limits), want);
  }
});

test('distanceBins: symmetric, zero diagonal, float32 distances', () => {
  const limits = distBinLimits();
  const x = Float32Array.from([0, 0, 0, 0.1, 0, 0, 0, 0.5, 0, 3, 4, 0]);
  const bins = distanceBins(x, 4, limits);
  for (let i = 0; i < 4; i++) {
    assert.equal(bins[i * 4 + i], 0);
    for (let j = 0; j < 4; j++) assert.equal(bins[i * 4 + j], bins[j * 4 + i]);
  }
  assert.equal(bins[1], 0); // exactly float32(0.1): on the first limit
  assert.equal(bins[2], bucketize(0.5, limits));
  assert.equal(bins[3], 63); // 5 nm
});

test('relPosCodes and the pair-table index', () => {
  assert.equal(REL_CODES, 66);
  assert.equal(DIFF_CHAIN_CODE, 65);
  assert.equal(PAIR_TABLE_ROWS, 4224);
  assert.equal(REGISTER_PAIR_ROW, 4224);
  const ridx = Int32Array.from([0, 1, 40, 0, 1]);
  const chain = Int32Array.from([1, 1, 1, 2, 2]);
  const rel = relPosCodes(ridx, chain);
  const at = (i, j) => rel[i * 5 + j];
  assert.equal(at(0, 0), 32);
  assert.equal(at(1, 0), 33); // ridx_i - ridx_j + 32
  assert.equal(at(0, 1), 31);
  assert.equal(at(2, 0), 64); // clipped high
  assert.equal(at(0, 2), 0); // clipped low
  assert.equal(at(0, 3), 65);
  assert.equal(at(4, 2), 65);
  assert.equal(at(4, 3), 33);

  const bins = Uint8Array.from([0, 63, 7]);
  assert.deepEqual([...pairTableIndex(bins, Uint8Array.from([0, 65, 32]))], [0, 4223, 7 * 66 + 32]);
});

test('linspace and schedules: endpoints, monotonicity, step count', () => {
  assert.equal(numSteps(0.005), 200);
  assert.equal(numSteps(0.01), 100);
  const lin = linspaceF32(0, 1, 201);
  assert.equal(lin[0], 0);
  assert.equal(lin[200], 1);
  assert.equal(lin[100], 0.5);

  for (const [mode, p] of [['uniform', null], ['power', 2], ['cos_sch_v_snr', 2], ['loglinear', null], ['edm', 7], ['log', 2]]) {
    for (const nsteps of [10, 200]) {
      const ts = getSchedule({ mode, nsteps, p });
      assert.equal(ts.length, nsteps + 1, mode);
      assert.equal(ts[0], 0, `${mode} starts at 0`);
      assert.equal(ts[nsteps], 1, `${mode} ends at 1`);
      for (let i = 1; i <= nsteps; i++) assert.ok(ts[i] >= ts[i - 1], `${mode} decreases at ${i}`);
    }
  }
  assert.throws(() => getSchedule({ mode: 'log', nsteps: 10 }), /needs p/);
  assert.throws(() => getSchedule({ mode: 'log', nsteps: 10, p: 0 }), /p > 0/);
  assert.throws(() => getSchedule({ mode: 'nope', nsteps: 10 }), /not recognized/);
});

test('log schedule: float32 emulation matches the closed form', () => {
  for (const [nsteps, p] of [[200, 2], [50, 2], [100, 3]]) {
    const ts = getSchedule({ mode: 'log', nsteps, p });
    const exact = logScheduleClosedForm(nsteps, p);
    for (let i = 0; i <= nsteps; i++) assert.ok(Math.abs(ts[i] - exact[i]) < 5e-7, `step ${i}: ${ts[i]} vs ${exact[i]}`);
  }
  // front-loaded: large steps first, small steps near t = 1
  const ts = getSchedule({ mode: 'log', nsteps: 200, p: 2 });
  assert.ok(ts[1] - ts[0] > 50 * (ts[200] - ts[199]));
});

test('getGt', () => {
  const t = Float32Array.from([0, 0.25, 0.5, 1]);
  const inv = getGt(t, { mode: '1/t' });
  assert.equal(inv[0], fround(1 / fround(0.01)));
  assert.ok(Math.abs(inv[1] - 1 / 0.26) < 1e-5);
  const us = getGt(t, { mode: 'us' });
  assert.ok(Math.abs(us[2] - 0.5 / 0.51) < 1e-6);
  assert.ok(us[3] >= 0 && us[3] < 1e-4); // t is clamped just below 1
  const tan = getGt(t, { mode: 'tan' });
  assert.ok(Math.abs(tan[2] - ((Math.PI / 2) * Math.SQRT1_2) / (Math.SQRT1_2 + 0.01)) < 1e-5);
  assert.deepEqual([...getGt(t, { mode: '1/t', clampVal: 2 })], [2, 2, fround(1 / fround(0.51)), fround(1 / fround(fround(1 - 1e-5) + 0.01))]);
  const powered = getGt(t, { mode: '1/t', p: 2 });
  for (const g of powered) assert.ok(Number.isFinite(g) && g >= 0);
  assert.throws(() => getGt(t, { mode: 'x' }), /not implemented/);
});

test('timeEmbedding: [sin ++ cos] of 2000 t f_k', () => {
  const zero = timeEmbedding(0);
  assert.equal(zero.length, 256);
  for (let k = 0; k < 128; k++) {
    assert.equal(zero[k], 0);
    assert.equal(zero[128 + k], 1);
  }
  const t = 0.3;
  const e = timeEmbedding(t);
  for (const k of [0, 1, 64, 127]) {
    const arg = 2000 * fround(t) * Math.exp((-k * Math.log(2000)) / 127);
    // float32 rounding of the argument (up to 600 rad here) limits agreement
    assert.ok(Math.abs(e[k] - Math.sin(arg)) < 2e-4, `sin ${k}`);
    assert.ok(Math.abs(e[128 + k] - Math.cos(arg)) < 2e-4, `cos ${k}`);
  }
  assert.ok(Math.abs(e[127] - Math.sin(fround(t))) < 1e-6); // the last frequency is 1 / 2000
});

test('indexEmbedding: [sin ++ cos] of ridx pi / 2056^(2k / 128), and table lookup', () => {
  const ridx = Int32Array.from([0, 1, 7, 300]);
  const e = indexEmbedding(ridx);
  assert.equal(e.length, 4 * 128);
  for (let k = 0; k < 64; k++) {
    assert.equal(e[k], 0);
    assert.equal(e[64 + k], 1);
  }
  ridx.forEach((r, i) => {
    for (const k of [0, 1, 20, 63]) {
      const arg = (r * Math.PI) / 2056 ** ((2 * k) / 128);
      assert.ok(Math.abs(e[i * 128 + k] - Math.sin(arg)) < 2e-4);
      assert.ok(Math.abs(e[i * 128 + 64 + k] - Math.cos(arg)) < 2e-4);
    }
  });
  // rows covered by a table are copied from it; rows beyond it are computed
  const table = new Float32Array(2 * 128).fill(0.25);
  const mixed = indexEmbedding(ridx, 128, { table });
  assert.ok(mixed.subarray(0, 256).every((v) => v === 0.25));
  assert.deepEqual([...mixed.subarray(256)], [...e.subarray(256)]);
});

test('flow: centring, clean-sample / velocity algebra and the Euler step', () => {
  const rng = createRng(11);
  const L = 17;
  const x = sampleReference(L, rng);
  for (let a = 0; a < 3; a++) {
    let sum = 0;
    for (let i = 0; i < L; i++) sum += x[3 * i + a];
    assert.ok(Math.abs(sum / L) < 1e-7);
  }
  assert.deepEqual([...center(Float32Array.from([1, 2, 3, 3, 4, 5]))], [-1, -1, -1, 1, 1, 1]);

  // With a centred output, x1 = x + (1 - t) o and v == o up to float32 rounding.
  const o = center(rng.fillNormal(new Float32Array(3 * L)));
  const t = fround(0.37);
  const { x1, v } = predictCleanAndV(o, x, t);
  for (let i = 0; i < x.length; i++) {
    assert.equal(x1[i], fround(x[i] + fround(fround(1 - t) * o[i])));
    assert.ok(Math.abs(v[i] - o[i]) < 1e-5);
  }
  assert.deepEqual(xtDot(x1, x, t), v);

  const dt = fround(0.01);
  const next = simulationStep(x, v, t, dt, 'vf');
  const raw = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) raw[i] = x[i] + fround(v[i] * dt);
  assert.deepEqual(next, center(raw));

  // 'sc' with zero noise and g = 0 reduces to 'vf'; with noise it is seeded and reproducible.
  const sc0 = simulationStep(x, v, t, dt, 'sc', { gt: 0, scScaleNoise: 0, rng: createRng(1) });
  assert.deepEqual(sc0, next);
  const a = simulationStep(x, v, t, dt, 'sc', { gt: 2, scScaleNoise: 0.5, rng: createRng(5) });
  const b = simulationStep(x, v, t, dt, 'sc', { gt: 2, scScaleNoise: 0.5, rng: createRng(5) });
  assert.deepEqual(a, b);
  assert.notDeepEqual(a, next);
  assert.throws(() => simulationStep(x, v, t, dt, 'nope'), /invalid sampling mode/);
});
