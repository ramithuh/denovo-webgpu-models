// PDB writer: Python-compatible fixed-point formatting, the standard layout, and 'upstream'
// mode byte-for-byte against the files IDPFold2 itself wrote.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';

import { formatFixed3, nmToAngstrom, toPdb } from '../../src/io/pdb.js';
import { parseSequence } from '../../src/io/sequence.js';
import { sha256Hex } from '../../src/util/hex.js';
import { fixtureUrl, loadFixture, skipUnless } from './helpers.mjs';

test("formatFixed3 is Python's f'{x:.3f}'", () => {
  const cases = [
    [0, '0.000'], [-0, '-0.000'], [1, '1.000'], [-1.5, '-1.500'],
    [0.0005, '0.001'], // 0.0005 is slightly above the tie in binary
    [0.0625, '0.062'], [0.1875, '0.188'], [-0.0625, '-0.062'], // exact ties go to even
    [0.3125, '0.312'], [0.4375, '0.438'], [2.5625, '2.562'], [1024.0625, '1024.062'],
    [-0.0001, '-0.000'], [0.0004999, '0.000'], [-9.9996, '-10.000'],
    [15.055999755859375, '15.056'], [-123.4565, '-123.457'], [999.9995, '1000.000'],
  ];
  for (const [x, want] of cases) assert.equal(formatFixed3(x), want, String(x));
  assert.throws(() => formatFixed3(NaN), RangeError);
  assert.throws(() => formatFixed3(Infinity), RangeError);
});

test('standard mode: columns, per-chain numbering, TER records', () => {
  const seq = parseSequence('AC:W');
  const pdb = toPdb(Float32Array.from([1, 2, 3, -4.5, 5.25, 6, 100.125, -200.5, 0]), seq);
  assert.deepEqual(pdb.split('\n'), [
    'ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C  ',
    'ATOM      2  CA  CYS A   2      -4.500   5.250   6.000  1.00  0.00           C  ',
    'TER       3      CYS A   2',
    'ATOM      4  CA  TRP B   1     100.125-200.500   0.000  1.00  0.00           C  ',
    'TER       5      TRP B   1',
    'END',
    '',
  ]);
  for (const line of pdb.split('\n').filter((l) => l.startsWith('ATOM'))) {
    assert.equal(line.length, 80);
    assert.equal(line.slice(12, 16), ' CA ');
    assert.equal(line.slice(76, 78), ' C');
  }
  const withModel = toPdb(new Float32Array(3), parseSequence('G'), { model: 7 });
  assert.ok(withModel.startsWith('MODEL        7\n'));
  assert.ok(withModel.endsWith('ENDMDL\nEND\n'));
});

test('toPdb rejects inconsistent input', () => {
  const seq = parseSequence('ACD');
  assert.throws(() => toPdb(new Float32Array(6), seq), /6 coordinates for 3 residues/);
  assert.throws(() => toPdb(new Float32Array(9), seq, { mode: 'fancy' }), /unknown mode/);
  assert.throws(() => toPdb(new Float32Array(9).fill(NaN), seq), RangeError);
  assert.throws(() => toPdb(new Float32Array(3), { aa: Int32Array.of(20), chain: Int32Array.of(1) }), RangeError);
});

test('nmToAngstrom multiplies in float32', () => {
  const nm = Float32Array.from([0.1, -1.23456, 3]);
  assert.deepEqual([...nmToAngstrom(nm)], [...nm].map((v) => Math.fround(v * 10)));
});

for (const stem of ['abeta40', 'homodimer', '4mvl']) {
  for (const precision of ['fp32', 'int8']) {
    const name = `${stem}.${precision}`;
    test(`upstream mode is byte-exact: ${name}.upstream.pdb`, { skip: skipUnless({ fixtures: [name] }) }, async () => {
      const fx = await loadFixture(name);
      const want = await readFile(fixtureUrl(fx.meta.pdb.file));
      const seq = parseSequence(fx.meta.chains.join(':'));
      assert.equal(seq.multimer, fx.meta.multimer);

      const fromAngstrom = toPdb(fx.get('final_angstrom'), seq, { mode: 'upstream' });
      assert.equal(fromAngstrom, want.toString('latin1'));
      assert.equal(await sha256Hex(new TextEncoder().encode(fromAngstrom)), fx.meta.pdb.sha256);

      // and from the model's own units
      assert.equal(toPdb(nmToAngstrom(fx.get('final_nm')), seq, { mode: 'upstream' }), fromAngstrom);
    });
  }
}
