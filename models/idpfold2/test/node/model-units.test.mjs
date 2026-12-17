// IDPFold2 reference internals that need the real weights but no long run: shipped tables vs
// their JS formulas, the register c = 0 AdaLN shortcut, the dense vs table pair bias, and the
// upstream expert-weight lookup.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  PAIR_TABLE_ROWS, REGISTER_PAIR_ROW, distBinLimits, distanceBins, indexEmbedding, pairTableIndex,
} from '../../src/idpfold2/features.js';
import { getSchedule, timeEmbedding } from '../../src/idpfold2/schedule.js';
import { parseSequence } from '../../src/io/sequence.js';
import { createRun, resolveSchedule } from '../../src/reference/flow-ref.js';
import { expertWeightOfToken } from '../../src/reference/idpfold2-ref.js';
import { maxAbsDiff, relRms } from '../../src/util/f32.js';
import { createRng } from '../../src/util/rng.js';
import { loadModel } from './idpfold2-parity.mjs';
import { WEIGHTS, loadFixture, skipUnless, stepName } from './helpers.mjs';

const skip = skipUnless({ weights: [WEIGHTS.idpfold2] });
const skipFixture = skipUnless({ weights: [WEIGHTS.idpfold2], fixtures: ['abeta40.int8'] });

/** A small two-chain problem with random coordinates and a random PLM embedding. */
function tinyCase(model, seed = 7) {
  const rng = createRng(seed);
  const seq = parseSequence('ACDEFGHIK:LMNPQ');
  const plm = rng.fillNormal(new Float32Array(seq.length * 1280));
  const x = rng.fillNormal(new Float32Array(seq.length * 3));
  for (let i = 0; i < x.length; i++) x[i] *= 0.8; // distances across most of the 0.1 - 3 nm bins
  return { seq, x, ctx: model.prepare(seq, plm) };
}

test('shipped derived tables agree with their JS formulas', { skip }, async () => {
  const model = await loadModel();
  const { derived, config } = model;

  assert.deepEqual([...derived.distBinLimits], [...distBinLimits()]);

  const ts = getSchedule({ mode: 'log', nsteps: 200, p: 2 });
  assert.equal(derived.ts.length, 201);
  assert.ok(maxAbsDiff(ts, derived.ts) <= 1e-6, `ts differs by ${maxAbsDiff(ts, derived.ts)}`);
  assert.equal(derived.ts[0], 0);
  assert.equal(derived.ts[200], 1);

  // float32 trig of arguments up to 2000 rad: the JS emulation is only good to ~5e-4, which
  // is why the PyTorch tables are shipped and preferred
  assert.equal(derived.timeEmb.length, 200 * config.t_emb_dim);
  for (let step = 0; step < 200; step++) {
    const shipped = model.timeEmbedding(derived.ts[step], step);
    const d = maxAbsDiff(timeEmbedding(derived.ts[step], config.t_emb_dim), shipped);
    assert.ok(d <= 5e-4, `time embedding step ${step} differs by ${d}`);
    assert.deepEqual(model.timeEmbedding(derived.ts[step]), timeEmbedding(derived.ts[step], config.t_emb_dim));
  }
  assert.throws(() => model.timeEmbedding(0.5, 200), RangeError);

  const rows = derived.idxEmb.length / config.idx_emb_dim;
  const ridx = Int32Array.from({ length: rows }, (_, i) => i);
  const d = maxAbsDiff(indexEmbedding(ridx, config.idx_emb_dim), derived.idxEmb);
  assert.ok(d <= 5e-4, `index embedding differs by ${d}`);
  assert.deepEqual(indexEmbedding(ridx, config.idx_emb_dim, { table: derived.idxEmb }), derived.idxEmb);
});

test('schedule resolution: shipped table only for the exact default run', { skip }, async () => {
  const model = await loadModel();
  const run = createRun(model);
  assert.equal(run.shipped, true);
  assert.equal(run.nsteps, 200);
  assert.equal(run.ts, model.derived.ts);
  assert.equal(run.mode, 'vf');
  assert.equal(run.gt.length, 200);
  assert.equal(resolveSchedule(model, { mode: 'log', p: 2, nsteps: 100 }).shipped, false);
  assert.equal(resolveSchedule(model, { mode: 'log', p: 3, nsteps: 200 }).shipped, false);
  assert.equal(resolveSchedule(model, { mode: 'uniform', p: null, nsteps: 200 }).shipped, false);
  const short = createRun(model, { nsteps: 20 });
  assert.equal(short.ts.length, 21);
  assert.equal(short.shipped, false);
});

test('register AdaLN shortcut: the static c = 0 vectors equal the literal algebra at c = 0', { skip }, async () => {
  const model = await loadModel();
  const zero = new Float64Array(model.condDim);
  const modules = model.condModules();
  assert.equal(modules.length, 10);
  let count = 0;
  for (const layer of modules) {
    assert.equal(layer.length, 7); // attention, shared expert, 5 routed experts
    for (const mod of layer) {
      const literal = model.condVectors(mod, zero);
      for (const key of ['gamma', 'beta', 'z']) {
        assert.equal(mod.register[key].length, model.dim);
        assert.equal(maxAbsDiff(mod.register[key], literal[key]), 0, `${key} of module ${count}`);
      }
      count += 1;
    }
  }
  assert.equal(count, 70);

  // and it is not what a residue sees
  const c = model.conditioning(model.timeEmbedding(0, 0));
  const residue = model.condVectors(modules[0][0], c);
  assert.ok(maxAbsDiff(residue.gamma, modules[0][0].register.gamma) > 1e-3);
});

test('pair bias: the 4225-row table form equals the literal dense form', { skip }, async () => {
  const model = await loadModel();
  const { seq, x, ctx } = tinyCase(model);
  const { L, N } = ctx;
  const H = model.heads;
  const R = model.numRegisters;
  assert.equal(model.pairTable.length, PAIR_TABLE_ROWS * model.pairDim);

  const bins = distanceBins(x, L, model.derived.distBinLimits);
  assert.ok(new Set(bins).size >= 20, 'the case should exercise many distance bins');
  assert.ok(new Set(ctx.rel).has(65) && seq.multimer);

  for (const step of [0, 120]) {
    const pairCond = model.pairConditioning(model.timeEmbedding(model.derived.ts[step], step));

    // The pair representation itself: the same arithmetic row by row, so bit-identical.
    const u = pairTableIndex(bins, ctx.rel);
    assert.ok(u.every((row) => row < REGISTER_PAIR_ROW));
    assert.equal(maxAbsDiff(model.pairReprRows(u, pairCond), model.densePairRepr(ctx, bins, pairCond)), 0);

    // The bias folds each layer's pair-LayerNorm affine into the projection, which reorders
    // float64 sums: equal to rounding, not bitwise.
    const table = model._pairBiasTable(ctx, bins, pairCond);
    const dense = model._pairBiasDense(ctx, bins, pairCond);
    assert.equal(table.length, 10);
    for (let l = 0; l < 10; l++) {
      assert.equal(table[l].length, N * N * H);
      const d = maxAbsDiff(table[l], dense[l]);
      assert.ok(d <= 1e-11, `step ${step} layer ${l}: table vs dense differ by ${d}`);
      // row 4224: any pair touching a register gets the constant W_bias b_pn
      for (const [i, j] of [[0, 0], [R - 1, N - 1], [N - 1, 0], [R, R - 1]]) {
        for (let h = 0; h < H; h++) {
          assert.equal(table[l][(i * N + j) * H + h], model.pairBiasOffset[l * H + h]);
        }
      }
    }
  }

  // end to end: one network evaluation in each mode
  const temb = model.timeEmbedding(model.derived.ts[50], 50);
  const a = model.forward(ctx, x, temb, { pairBias: 'table' });
  const b = model.forward(ctx, x, temb, { pairBias: 'dense' });
  assert.ok(relRms(a, b) <= 1e-10, `table vs dense output relRMS ${relRms(a, b)}`);
  assert.throws(() => model.forward(ctx, x, temb, { pairBias: 'sparse' }), /unknown pairBias/);
  assert.throws(() => model.forward(ctx, x.subarray(3), temb), /residues/);
});

test('pair representation and attention bias vs the PyTorch fixture, both forms', { skip: skipFixture }, async () => {
  const [model, fx] = await Promise.all([loadModel(), loadFixture('abeta40.int8')]);
  const seq = parseSequence(fx.meta.chains.join(':'));
  const ctx = model.prepare(seq, fx.get('plm_emb'));
  const { L } = ctx;
  const D = model.pairDim;
  const step = 100;
  const g = (name) => fx.get(stepName(step, name));

  const pairCond = model.pairConditioning(g('temb'));
  const bins = distanceBins(g('x_t'), L, model.derived.distBinLimits);
  assert.deepEqual([...bins], [...g('dist_bin')]);

  const dense = model.densePairRepr(ctx, bins, pairCond);
  assert.deepEqual(fx.shape(stepName(step, 'pair')), [L, L, D]);
  assert.ok(relRms(dense, g('pair')) <= 1e-5, `pair relRMS ${relRms(dense, g('pair'))}`);

  const ij = fx.get('pair_sample_ij');
  const rows = new Uint16Array(ij.length / 2);
  const u = pairTableIndex(bins, ctx.rel);
  for (let k = 0; k < rows.length; k++) rows[k] = u[ij[2 * k] * L + ij[2 * k + 1]];
  const sampled = model.pairReprRows(rows, pairCond);
  assert.ok(relRms(sampled, g('pair_sample')) <= 1e-5, `pair_sample relRMS ${relRms(sampled, g('pair_sample'))}`);

  const table = model._pairBiasTable(ctx, bins, pairCond);
  const literal = model._pairBiasDense(ctx, bins, pairCond);
  for (let l = 0; l < 10; l++) {
    const want = g(`layer${l}.attn_bias`);
    assert.ok(relRms(table[l], want) <= 1e-5, `layer ${l} table bias relRMS ${relRms(table[l], want)}`);
    assert.ok(relRms(literal[l], want) <= 1e-5, `layer ${l} dense bias relRMS ${relRms(literal[l], want)}`);
  }
});

test('MoE: routing and the upstream expert-weight lookup', { skip: skipFixture }, async () => {
  const [model, fx] = await Promise.all([loadModel(), loadFixture('abeta40.int8')]);
  // Both experts of token i are scaled by entry i of the flattened [N, 2] weight array.
  const w = Float64Array.from([0.9, 0.1, 0.6, 0.4, 0.7, 0.3]);
  assert.deepEqual([0, 1, 2].map((i) => expertWeightOfToken(w, i)), [0.9, 0.1, 0.6]);

  // route() on PyTorch's own layer input reproduces its probabilities, top-2 and weights
  const N = fx.meta.length + fx.meta.num_registers;
  for (const l of [0, 9]) {
    const x = Float64Array.from(fx.get(stepName(0, `layer${l}.x_attn`)));
    const r = model.route(x, N, model.layers[l].router);
    assert.deepEqual([...r.top2], [...fx.get(stepName(0, `layer${l}.router_top2`))]);
    assert.ok(relRms(r.probs, fx.get(stepName(0, `layer${l}.router_probs`))) <= 1e-5);
    assert.ok(relRms(r.weights, fx.get(stepName(0, `layer${l}.router_weights`))) <= 1e-5);
    assert.ok(r.minMargin > 0);
    for (let i = 0; i < N; i++) {
      assert.notEqual(r.top2[2 * i], r.top2[2 * i + 1]);
      assert.ok(r.weights[2 * i] >= r.weights[2 * i + 1]);
      assert.ok(Math.abs(r.weights[2 * i] + r.weights[2 * i + 1] - 1) < 1e-12);
    }
  }
});
