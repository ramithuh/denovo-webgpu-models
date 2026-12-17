// Chained sampling on abeta40 from the fixture's x0: the CPU INT8 reference has to follow the
// PyTorch INT8 trajectory. The default run is the first 5 steps; the full 200-step trajectory
// (~10 min on the CPU) runs with IDPFOLD2_FULL_TRAJECTORY=1.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { toPdb, nmToAngstrom } from '../../src/io/pdb.js';
import { parseSequence } from '../../src/io/sequence.js';
import { sample } from '../../src/reference/flow-ref.js';
import { rmsd } from '../../src/util/f32.js';
import { loadModel } from './idpfold2-parity.mjs';
import { WEIGHTS, loadFixture, skipUnless } from './helpers.mjs';

/** Unaligned C-alpha RMSD of the trajectory against PyTorch INT8, in angstrom. */
const RMSD_ANGSTROM = 0.005;
const FULL = Boolean(process.env.IDPFOLD2_FULL_TRAJECTORY);
const skip = skipUnless({ weights: [WEIGHTS.idpfold2], fixtures: ['abeta40.int8'] });

async function follow(t, endStep) {
  const [model, fx] = await Promise.all([loadModel(), loadFixture('abeta40.int8')]);
  const seq = parseSequence(fx.meta.chains.join(':'));
  const ctx = model.prepare(seq, fx.get('plm_emb'));
  const L = seq.length;
  const trajectory = fx.get('trajectory');
  assert.deepEqual(fx.shape('trajectory'), [fx.meta.nsteps + 1, L, 3]);
  const frame = (i) => trajectory.subarray(i * 3 * L, (i + 1) * 3 * L);
  assert.deepEqual([...frame(0)], [...fx.get('x0')]);

  let worst = 0;
  const { x, run } = sample(model, ctx, {
    x0: fx.get('x0'),
    endStep,
    onStep(step, { xNext }) {
      const d = 10 * rmsd(xNext, frame(step + 1));
      worst = Math.max(worst, d);
      assert.ok(d <= RMSD_ANGSTROM, `after step ${step}: RMSD ${d} A`);
    },
  });
  assert.equal(run.nsteps, fx.meta.nsteps);
  const final = 10 * rmsd(x, frame(endStep));
  t.diagnostic(`abeta40, ${endStep} chained steps: RMSD vs PyTorch INT8 ${final.toExponential(2)} A (worst along the way ${worst.toExponential(2)} A)`);
  return { x, fx, seq };
}

test('abeta40: 5 chained steps follow the PyTorch INT8 trajectory (<= 0.005 A)', { skip }, async (t) => {
  await follow(t, 5);
});

test('abeta40: full 200-step trajectory and final structure (<= 0.005 A)',
  { skip: skip || (FULL ? false : 'set IDPFOLD2_FULL_TRAJECTORY=1 (about 10 minutes)') }, async (t) => {
    const { x, fx, seq } = await follow(t, 200);
    const d = 10 * rmsd(x, fx.get('final_nm'));
    assert.ok(d <= RMSD_ANGSTROM, `final RMSD ${d} A`);
    // PDB text may differ only where a coordinate sits on a rounding boundary
    const want = toPdb(fx.get('final_angstrom'), seq, { mode: 'upstream' }).split('\n');
    const got = toPdb(nmToAngstrom(x), seq, { mode: 'upstream' }).split('\n');
    const differing = got.filter((line, i) => line !== want[i]).length;
    t.diagnostic(`final PDB: ${differing} of ${got.length} lines differ from PyTorch INT8`);
  });
