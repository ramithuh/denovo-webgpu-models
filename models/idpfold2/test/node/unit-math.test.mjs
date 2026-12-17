// Unit tests for the CPU reference math and the small utilities. No weights needed.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  denseWeight, erf, gelu, layerNorm, linear, sigmoid, silu, softmaxInPlace, swiglu,
} from '../../src/reference/math.js';
import { float16ToFloat32Array, relRms } from '../../src/util/f32.js';
import { fromHex, sha256Hex, toHex } from '../../src/util/hex.js';
import { createRng, mulberry32 } from '../../src/util/rng.js';
import { dequantizeRows, toFloat32 } from '../../src/weights/dequant.js';

// --- high-precision erf: Maclaurin series in 320-bit fixed point ------------------------------

const BITS = 320n;
const ONE = 1n << BITS;

function sqrtBig(n) {
  let x = 1n << BigInt((n.toString(2).length + 1) >> 1);
  for (;;) {
    const y = (x + n / x) >> 1n;
    if (y >= x) return x;
    x = y;
  }
}

function atanInv(q) { // atan(1 / q) in fixed point
  let term = ONE / q;
  let sum = term;
  const q2 = q * q;
  for (let k = 1n; term !== 0n; k++) {
    term /= q2;
    sum += (k % 2n ? -1n : 1n) * (term / (2n * k + 1n));
  }
  return sum;
}

const PI = 4n * (4n * atanInv(5n) - atanInv(239n));
const TWO_OVER_SQRT_PI = (2n * ONE * ONE) / sqrtBig(PI * ONE);

function toFixed(x) { // exact: a double is an integer times a power of two
  let scaled = x;
  let shift = 0n;
  while (!Number.isInteger(scaled)) {
    scaled *= 2;
    shift += 1n;
  }
  return (BigInt(scaled) * ONE) >> shift;
}

function fromFixed(v) {
  const negative = v < 0n;
  const a = negative ? -v : v;
  const drop = BigInt(Math.max(0, a.toString(2).length - 64));
  const value = Number(a >> drop) * 2 ** Number(drop - BITS);
  return negative ? -value : value;
}

function erfReference(x) {
  const fx = toFixed(x);
  const x2 = (fx * fx) >> BITS;
  let term = fx; // x^(2n+1) / n!
  let sum = fx;
  for (let n = 1n; term !== 0n; n++) {
    term = -((term * x2) >> BITS) / n;
    sum += term / (2n * n + 1n);
  }
  return fromFixed((sum * TWO_OVER_SQRT_PI) >> BITS);
}

test('erf: within 1 ulp of a 320-bit reference across every branch', () => {
  assert.equal(erfReference(1), 0.8427007929497149);
  assert.equal(erfReference(0.5), 0.5204998778130465);
  const rng = mulberry32(1);
  // The series loses ~x^2 / ln 2 bits to cancellation, so it is only used up to 6.5.
  const xs = [1e-10, 3e-9, 4e-9, 0.1, 0.5, 0.84374, 0.84375, 1, 1.2499, 1.25, 2, 2.857, 2.8572, 3, 5.99, 6];
  for (let i = 0; i < 3000; i++) xs.push(rng() * 6.5);
  let worst = 0;
  for (const x of xs) {
    for (const s of [x, -x]) {
      const want = erfReference(s);
      const got = erf(s);
      worst = Math.max(worst, Math.abs(got - want) / (Math.abs(want) * 2 ** -52));
    }
  }
  assert.ok(worst <= 1.5, `worst error ${worst} ulp`);
  assert.equal(erf(1), 0.8427007929497149);
  assert.equal(erf(2), 0.9953222650189527);
  assert.equal(erf(0), 0);
  assert.equal(erf(1e-300), 1e-300 * 1.1283791670955126);
  assert.equal(erf(7), 1);
  assert.equal(erf(-30), -1);
  assert.equal(erf(Infinity), 1);
  assert.equal(erf(-Infinity), -1);
  assert.ok(Number.isNaN(erf(NaN)));
  assert.ok(Object.is(erf(-0), -0));
});

test('gelu is the exact erf form, not the tanh approximation', () => {
  assert.ok(Math.abs(gelu(1) - 0.8413447460685429) < 1e-15);
  assert.ok(Math.abs(gelu(-1) - -0.15865525393145707) < 1e-15);
  assert.ok(Math.abs(gelu(0.5) - 0.34573123063700656) < 1e-15);
  assert.equal(gelu(0), 0);
  const tanhForm = (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));
  let gap = 0;
  for (let x = -4; x <= 4; x += 0.01) gap = Math.max(gap, Math.abs(gelu(x) - tanhForm(x)));
  assert.ok(gap > 1e-4, `the tanh form is within ${gap} everywhere`);
});

test('sigmoid, silu and swiglu (first half value, second half gate)', () => {
  assert.equal(sigmoid(0), 0.5);
  assert.ok(Math.abs(silu(2) - 2 / (1 + Math.exp(-2))) < 1e-16);
  const out = swiglu(Float64Array.of(3, 5, 0, 2, /* row 2 */ 1, 1, -1, 0), 2, 4);
  assert.deepEqual([...out], [3 * silu(0), 5 * silu(2), 1 * silu(-1), 1 * silu(0)]);
});

test('layerNorm: population variance, eps 1e-5, optional affine, LN(0) = bias', () => {
  const x = Float64Array.of(1, 2, 3, 4, /* row 2 */ 0, 0, 0, 0);
  const plain = layerNorm(x, 2, 4);
  const inv = 1 / Math.sqrt(1.25 + 1e-5);
  assert.deepEqual([...plain.subarray(0, 4)], [-1.5 * inv, -0.5 * inv, 0.5 * inv, 1.5 * inv]);
  const w = [2, 2, 2, 2];
  const b = [0.5, -0.5, 1, 7];
  const affine = layerNorm(x, 2, 4, w, b);
  assert.deepEqual([...affine.subarray(0, 4)], [-1.5 * inv * 2 + 0.5, -0.5 * inv * 2 - 0.5, 0.5 * inv * 2 + 1, 1.5 * inv * 2 + 7]);
  assert.deepEqual([...affine.subarray(4)], b);
});

test('softmax is shift-invariant and survives large logits', () => {
  const a = softmaxInPlace(Float64Array.of(1, 2, 3));
  const b = softmaxInPlace(Float64Array.of(1001, 1002, 1003));
  assert.ok(relRms(a, b) < 1e-15);
  assert.ok(Math.abs(a[0] + a[1] + a[2] - 1) < 1e-15);
  const partial = softmaxInPlace(Float64Array.of(9, 0, 0, 9), 1, 2);
  assert.deepEqual([...partial], [9, 0.5, 0.5, 9]);
});

function naiveLinear(dense, R, K, x, M, bias) {
  const y = new Float64Array(M * R);
  for (let m = 0; m < M; m++) {
    for (let r = 0; r < R; r++) {
      let acc = 0;
      for (let k = 0; k < K; k++) acc += dense[r * K + k] * x[m * K + k];
      y[m * R + r] = acc + (bias ? bias[r] : 0);
    }
  }
  return y;
}

test('linear: int8 per-row symmetric (padded rows) and float weights match a naive matmul', () => {
  const rng = createRng(7);
  for (const [R, K] of [[5, 8], [7, 13], [3, 405], [16, 64], [2, 1]]) {
    const S = (K + 3) & ~3;
    const q = new Int8Array(R * S);
    for (let r = 0; r < R; r++) for (let k = 0; k < K; k++) q[r * S + k] = Math.round(rng.uniform() * 254 - 127);
    const scale = Float32Array.from({ length: R }, () => 0.001 + rng.uniform() * 0.01);
    const bias = Float32Array.from({ length: R }, () => rng.normal());
    const int8 = { name: 'q', dtype: 'int8', shape: [R, K], rows: R, cols: K, colsPadded: S, data: q, scale };
    const dense = dequantizeRows(q, scale, R, K, S);
    assert.deepEqual(toFloat32(int8), dense);
    const float = denseWeight('f', dense, R, K);
    // every remainder of the 8- and 4-token blocks
    for (const M of [1, 2, 3, 4, 5, 7, 8, 9, 12, 13, 21]) {
      const x = Float64Array.from({ length: M * K }, () => rng.normal());
      for (const b of [null, bias]) {
        const want = naiveLinear(dense, R, K, x, M, b);
        assert.ok(relRms(linear(int8, x, M, b), want) < 1e-6, `int8 R=${R} K=${K} M=${M}`); // scale applied after the sum
        assert.ok(relRms(linear(float, x, M, b), want) < 1e-13, `float R=${R} K=${K} M=${M}`);
      }
    }
  }
});

test('float16 decoding is exact', () => {
  const bits = Uint16Array.of(0x0000, 0x8000, 0x3c00, 0xc000, 0x3555, 0x0001, 0x03ff, 0x7bff, 0x7c00, 0xfc00, 0x3a00);
  assert.deepEqual([...float16ToFloat32Array(bits)],
    [0, -0, 1, -2, 0.333251953125, 2 ** -24, 1023 * 2 ** -24, 65504, Infinity, -Infinity, 0.75]);
  assert.ok(Number.isNaN(float16ToFloat32Array(Uint16Array.of(0x7e00))[0]));
});

test('hex helpers and Web Crypto SHA-256', async () => {
  assert.equal(toHex(Uint8Array.of(0, 1, 0xab, 0xff)), '0001abff');
  assert.deepEqual([...fromHex('0001abff')], [0, 1, 0xab, 0xff]);
  assert.throws(() => fromHex('abc'));
  assert.equal(await sha256Hex(new TextEncoder().encode('abc').buffer),
    'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
});

test('rng: Mulberry32 is reproducible and Box-Muller has unit moments', () => {
  const a = mulberry32(42);
  const b = mulberry32(42);
  const first = [a(), a(), a()];
  assert.deepEqual(first, [b(), b(), b()]);
  assert.notEqual(first[0], mulberry32(43)());
  assert.ok(first.every((u) => u >= 0 && u < 1));
  // Frozen stream: a change to the generator must be deliberate.
  assert.deepEqual(first.map((u) => Math.round(u * 2 ** 32)), [2581720956, 1925393290, 3661312704]);

  const n = 200000;
  const z = createRng(123).fillNormal(new Float64Array(n));
  let mean = 0;
  let sq = 0;
  let fourth = 0;
  for (const v of z) {
    mean += v / n;
    sq += (v * v) / n;
    fourth += v ** 4 / n;
  }
  assert.ok(Math.abs(mean) < 0.01, `mean ${mean}`);
  assert.ok(Math.abs(sq - 1) < 0.01, `variance ${sq}`);
  assert.ok(Math.abs(fourth - 3) < 0.1, `fourth moment ${fourth}`);
  assert.deepEqual([...createRng(5).fillNormal(new Float64Array(4))], [...createRng(5).fillNormal(new Float64Array(4))]);
});
