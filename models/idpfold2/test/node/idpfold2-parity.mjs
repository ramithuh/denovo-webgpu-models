// Shared body of the per-case IDPFold2 parity tests (CPU INT8 reference vs the PyTorch INT8
// fixture, and INT8 forced onto the FP32 run's inputs).
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';

import { parseSequence } from '../../src/io/sequence.js';
import { createRun, flowStep } from '../../src/reference/flow-ref.js';
import { IdpFold2Reference } from '../../src/reference/idpfold2-ref.js';
import { maxAbsDiff, relRms } from '../../src/util/f32.js';
import { WEIGHTS, fixtureUrl, loadFixture, loadStore, skipUnless, stepName } from './helpers.mjs';

/** CPU INT8 vs PyTorch INT8, single step. */
export const SINGLE_STEP_REL_RMS = 1e-4;
/** INT8 vs FP32 on identical inputs, single step (Milestone 2A decision). */
export const FORCED_INT8_VS_FP32_REL_RMS = 0.015;

const NUM_LAYERS = 10;

let modelPromise;
/** One IdpFold2Reference per test process. */
export function loadModel() {
  modelPromise ??= loadStore(WEIGHTS.idpfold2).then((store) => new IdpFold2Reference(store));
  return modelPromise;
}

const mismatches = (a, b) => {
  assert.equal(a.length, b.length);
  let n = 0;
  for (let i = 0; i < a.length; i++) n += a[i] !== b[i];
  return n;
};

const gate = (value, limit, what) => assert.ok(value <= limit, `${what}: ${value.toExponential(3)} > ${limit}`);

/** Static (step-independent) inputs against the fixture; returns the prepared context. */
export function checkStatic(model, fx) {
  const seq = parseSequence(fx.meta.chains.join(':'));
  assert.equal(seq.length, fx.meta.length);
  assert.equal(seq.multimer, fx.meta.multimer);
  assert.deepEqual([...seq.aa], [...fx.get('residue_type')]);
  assert.deepEqual([...seq.ridx], [...fx.get('ridx')]);
  assert.deepEqual([...seq.chain], [...fx.get('chain')]);
  assert.deepEqual([...seq.brk], [...fx.get('brk')]);

  const ctx = model.prepare(seq, fx.get('plm_emb'));
  assert.equal(ctx.N, seq.length + fx.meta.num_registers);
  gate(maxAbsDiff(ctx.iemb, fx.get('iemb')), 1e-6, 'iemb max abs diff');
  gate(relRms(ctx.sInit, fx.get('s_init')), 1e-5, 's_init relRMS');
  assert.equal(mismatches(ctx.rel, fx.get('rel_pos_code')), 0, 'rel_pos_code');
  const same = fx.get('same_chain');
  for (let i = 0; i < same.length; i++) assert.equal(ctx.rel[i] !== 65, same[i] !== 0);
  return ctx;
}

/**
 * Runs one sampling step from the fixture's own x_t and checks every recorded intermediate.
 * Returns the summary numbers for the test log.
 */
export function checkStep(model, ctx, run, fx, step) {
  const g = (name) => fx.get(stepName(step, name));
  const tag = `step ${step}`;
  const taps = {};
  const r = flowStep(model, ctx, g('x_t'), step, run, taps);

  assert.equal(r.t, g('t')[0], `${tag} t`);
  assert.equal(r.dt, g('dt')[0], `${tag} dt`);
  assert.deepEqual([...model.timeEmbedding(r.t, step)], [...g('temb')], `${tag} temb`);
  gate(relRms(taps.c, g('c')), 1e-5, `${tag} c relRMS`);
  assert.equal(mismatches(taps.dist_bin, g('dist_bin')), 0, `${tag} dist_bin`);

  let worstLayer = 0;
  let routedTokens = 0;
  let minMargin = Infinity;
  for (let l = 0; l < NUM_LAYERS; l++) {
    const lt = `${tag} layer ${l}`;
    const top2 = taps[`layer${l}.router_top2`];
    const margin = taps[`layer${l}.router_min_margin`];
    // 100% top-2 agreement, in order (upstream's weights depend on the order too)
    assert.equal(mismatches(top2, g(`layer${l}.router_top2`)), 0, `${lt} router top-2 (min relative margin ${margin})`);
    routedTokens += top2.length / 2;
    minMargin = Math.min(minMargin, margin);
    gate(relRms(taps[`layer${l}.router_probs`], g(`layer${l}.router_probs`)), 1e-4, `${lt} router_probs relRMS`);
    gate(relRms(taps[`layer${l}.router_weights`], g(`layer${l}.router_weights`)), 1e-4, `${lt} router_weights relRMS`);
    gate(relRms(taps[`layer${l}.x_attn`], g(`layer${l}.x_attn`)), SINGLE_STEP_REL_RMS, `${lt} x_attn relRMS`);
    const xOut = relRms(taps[`layer${l}.x_out`], g(`layer${l}.x_out`));
    gate(xOut, SINGLE_STEP_REL_RMS, `${lt} x_out relRMS`);
    worstLayer = Math.max(worstLayer, xOut);
    if (fx.has(stepName(step, `layer${l}.attn_bias`))) {
      gate(relRms(taps[`layer${l}.attn_bias`], g(`layer${l}.attn_bias`)), 1e-5, `${lt} attn_bias relRMS`);
    }
  }

  const coors = relRms(r.o, g('coors_pred'));
  gate(coors, SINGLE_STEP_REL_RMS, `${tag} coors_pred relRMS`);
  gate(relRms(r.xNext, g('x_next')), SINGLE_STEP_REL_RMS, `${tag} x_next relRMS`);
  gate(relRms(r.x1, g('x1_pred')), SINGLE_STEP_REL_RMS, `${tag} x1_pred relRMS`);
  // v = (center(x1) - center(x)) / (1 - t) in float32: near t = 1 the subtraction cancels and
  // 1 - t is ~2e-4, so float32 rounding alone is worth ~1e-4 there.
  const v = relRms(r.v, g('v'));
  gate(v, r.t > 0.99 ? 1e-3 : SINGLE_STEP_REL_RMS, `${tag} v relRMS`);
  return { coors, worstLayer, v, routedTokens, minMargin };
}

/** Registers the parity tests of one case. */
export function parityTests(stem, { steps, forcedSteps }) {
  const int8 = `${stem}.int8`;
  const fp32 = `${stem}.fp32`;

  test(`${stem}: CPU INT8 vs PyTorch INT8, single step at ${steps.join(', ')}`,
    { skip: skipUnless({ weights: [WEIGHTS.idpfold2], fixtures: [int8] }) }, async (t) => {
      const [model, fx] = await Promise.all([loadModel(), loadFixture(int8)]);
      const ctx = checkStatic(model, fx);
      const run = createRun(model);
      assert.equal(run.shipped, true);
      assert.equal(run.nsteps, fx.meta.nsteps);
      assert.deepEqual([...run.ts], [...fx.get('ts')]);
      for (const step of steps) {
        const s = checkStep(model, ctx, run, fx, step);
        t.diagnostic(`${stem} step ${step}: coors_pred relRMS ${s.coors.toExponential(2)}, worst layer x_out ` +
          `${s.worstLayer.toExponential(2)}, v ${s.v.toExponential(2)}, router top-2 ${s.routedTokens}/${s.routedTokens} ` +
          `(min relative margin ${s.minMargin.toExponential(2)})`);
      }
    });

  test(`${stem}: INT8 forced onto the FP32 inputs, single step at ${forcedSteps.join(', ')} (<= ${FORCED_INT8_VS_FP32_REL_RMS})`,
    { skip: skipUnless({ weights: [WEIGHTS.idpfold2], fixtures: [fp32] }) }, async (t) => {
      const [model, fx] = await Promise.all([loadModel(), loadFixture(fp32)]);
      const index = JSON.parse(await readFile(fixtureUrl('index.meta.json'), 'utf8'));
      const recorded = index.cases[stem].int8_vs_fp32.forced_single_step_rel_rms;
      const ctx = model.prepare(parseSequence(fx.meta.chains.join(':')), fx.get('plm_emb'));
      const run = createRun(model);
      for (const step of forcedSteps) {
        const r = flowStep(model, ctx, fx.get(stepName(step, 'x_t')), step, run);
        const got = relRms(r.o, fx.get(stepName(step, 'coors_pred')));
        const want = recorded[stepName(step, '').slice(0, -1)];
        t.diagnostic(`${stem} step ${step}: INT8 vs FP32 coors_pred relRMS ${got.toFixed(5)} (PyTorch INT8: ${want.toFixed(5)})`);
        gate(got, FORCED_INT8_VS_FP32_REL_RMS, `step ${step} INT8 vs FP32 coors_pred relRMS`);
        // the JS number is the PyTorch INT8 number, not merely under the same gate
        gate(Math.abs(got - want) / want, 0.01, `step ${step} forced relRMS vs the PyTorch-recorded ${want}`);
      }
    });
}
