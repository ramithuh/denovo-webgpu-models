// ESM-2 650M CPU INT8 reference vs the PyTorch INT8 fixture on abeta40: tokens, the tapped
// hidden states (layers 1, 17, 33) and the per-residue embedding that feeds IDPFold2.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { encode } from '../../src/esm2/tokenizer.js';
import { parseSequence } from '../../src/io/sequence.js';
import { Esm2Reference } from '../../src/reference/esm2-ref.js';
import { cosine, relRms } from '../../src/util/f32.js';
import { WEIGHTS, loadFixture, loadStore, skipUnless } from './helpers.mjs';

const REL_RMS = 1e-4;
const COSINE = 0.999999;

/** Smallest per-row cosine between two [rows, dim] arrays. */
function minRowCosine(a, b, dim) {
  let min = Infinity;
  for (let o = 0; o < a.length; o += dim) min = Math.min(min, cosine(a.subarray(o, o + dim), b.subarray(o, o + dim)));
  return min;
}

test('ESM-2 650M: abeta40 embedding and layer 1 / 17 / 33 hidden states vs PyTorch INT8',
  { skip: skipUnless({ weights: [WEIGHTS.esm2], fixtures: ['abeta40.int8'] }) }, async (t) => {
    const [store, fx] = await Promise.all([loadStore(WEIGHTS.esm2), loadFixture('abeta40.int8')]);
    const model = new Esm2Reference(store);
    const [sequence] = fx.meta.chains;
    const D = model.dim;

    const tokens = encode(sequence);
    assert.deepEqual([...tokens], [...fx.get('esm.chain0.tokens')]);

    const taps = {};
    const hidden = model.forward(tokens, { taps, tapLayers: [1, 17] });
    for (const name of ['embed', 'h1', 'h17', 'h33_pre_ln', 'h33']) {
      const want = fx.get(`esm.chain0.${name}`);
      assert.equal(taps[name].length, want.length, name);
      const rr = relRms(taps[name], want);
      const cos = minRowCosine(taps[name], want, D);
      t.diagnostic(`${name}: relRMS ${rr.toExponential(2)}, min token cosine 1 - ${(1 - cos).toExponential(1)}`);
      assert.ok(rr <= REL_RMS, `${name} relRMS ${rr}`);
      assert.ok(cos >= COSINE, `${name} min cosine ${cos}`);
    }
    assert.equal(relRms(taps.embed, fx.get('esm.chain0.embed')), 0, 'the scaled token embedding is exact');
    assert.deepEqual(hidden, taps.h33);

    // the embedding handed to IDPFold2: <cls> and <eos> dropped, float32
    const plm = Float32Array.from(hidden.subarray(D, (tokens.length - 1) * D));
    for (const name of ['esm.chain0.plm_emb', 'plm_emb']) {
      const want = fx.get(name);
      assert.deepEqual(fx.shape(name), [sequence.length, D]);
      const rr = relRms(plm, want);
      const cos = minRowCosine(plm, want, D);
      t.diagnostic(`${name}: relRMS ${rr.toExponential(2)}, min residue cosine 1 - ${(1 - cos).toExponential(1)}`);
      assert.ok(rr <= REL_RMS, `${name} relRMS ${rr}`);
      assert.ok(cos >= COSINE, `${name} min cosine ${cos}`);
    }

    // embedChains concatenates per-chain embeddings and runs identical chains once
    let runs = 0;
    const stub = Object.create(model, { embed: { value: () => (runs += 1, plm) } });
    const dimer = stub.embedChains(parseSequence(`${sequence}:${sequence}`).chains);
    assert.equal(runs, 1);
    assert.equal(dimer.length, 2 * plm.length);
    assert.deepEqual(dimer.subarray(plm.length), plm);
  });
