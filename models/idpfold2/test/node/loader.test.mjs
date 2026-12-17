// Manifest validation and the weight loader, on a small synthetic weight set served by an
// in-memory fetch, then tensor accounting for the real INT8 sets through the same loader.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';

import { Esm2Reference } from '../../src/reference/esm2-ref.js';
import { IdpFold2Reference } from '../../src/reference/idpfold2-ref.js';
import { linear } from '../../src/reference/math.js';
import { dequantizeRows, toFloat32 } from '../../src/weights/dequant.js';
import { loadWeights } from '../../src/weights/loader.js';
import { parseManifest } from '../../src/weights/manifest.js';
import { WEIGHTS, loadStore, skipUnless } from './helpers.mjs';

const BASE = 'https://weights.test/tiny/';
const sha = (bytes) => createHash('sha256').update(bytes).digest('hex');

/** Two shards: an int8 [2, 3] matrix (row stride 4) with its scale and a float16 bias; a float32 table. */
function tinySet() {
  const shard0 = new Uint8Array(20);
  new Int8Array(shard0.buffer, 0, 8).set([1, -2, 3, 0, 127, -127, 5, 0]);
  new Float32Array(shard0.buffer, 8, 2).set([0.5, 0.25]);
  new Uint16Array(shard0.buffer, 16, 2).set([0x3c00, 0xc000]); // 1, -2
  const shard1 = new Uint8Array(new Float32Array([1.5, -2.5, 3.5]).buffer);
  const manifest = {
    format: 'idpfold2-webgpu/weights/1',
    model: 'tiny',
    precision: 'int8',
    config: { hello: 'world' },
    shard_limit_bytes: 64,
    total_bytes: 32,
    accounting: {
      source_tensors: 3, exported: 2, source_derived: [{ name: 'buf', as: 'derived.table' }], excluded: [],
      derived_tensors: 1, scale_tensors: 1, unaccounted: 0,
    },
    shards: [
      { file: 'tiny-000.bin', bytes: 20, sha256: sha(shard0) },
      { file: 'tiny-001.bin', bytes: 12, sha256: sha(shard1) },
    ],
    tensors: [
      {
        name: 'w', dtype: 'int8', shape: [2, 3], source: 'checkpoint', cols_padded: 4,
        quant: { scheme: 'per_row_symmetric', scale: 'w#scale' }, shard: 0, offset: 0, bytes: 8,
      },
      { name: 'w#scale', dtype: 'float32', shape: [2], source: 'quant_scale', shard: 0, offset: 8, bytes: 8 },
      { name: 'b', dtype: 'float16', shape: [2], source: 'checkpoint', shard: 0, offset: 16, bytes: 4 },
      { name: 'derived.table', dtype: 'float32', shape: [3], source: 'derived', shard: 1, offset: 0, bytes: 12 },
    ],
  };
  return { manifest, files: { 'tiny-000.bin': shard0, 'tiny-001.bin': shard1 } };
}

/** In-memory fetch that records what it served and how responses were consumed. */
function memoryFetch(set, { delay = 0 } = {}) {
  const log = { urls: [], clones: 0, bodyReads: 0, inFlight: 0, maxInFlight: 0 };
  const files = { 'manifest.json': new TextEncoder().encode(JSON.stringify(set.manifest)), ...set.files };
  const fetchImpl = async (url) => {
    log.urls.push(String(url));
    const name = String(url).slice(BASE.length);
    log.inFlight += 1;
    log.maxInFlight = Math.max(log.maxInFlight, log.inFlight);
    if (delay) await new Promise((resolve) => setTimeout(resolve, delay));
    log.inFlight -= 1;
    if (!(name in files)) return new Response(null, { status: 404 });
    const res = new Response(files[name].slice());
    res.clone = () => {
      log.clones += 1;
      throw new Error('Response.clone() must not be used');
    };
    const arrayBuffer = res.arrayBuffer.bind(res);
    res.arrayBuffer = () => {
      log.bodyReads += 1;
      return arrayBuffer();
    };
    return res;
  };
  return { fetchImpl, log };
}

/** Minimal Cache Storage stand-in. */
function memoryCache() {
  const entries = new Map();
  return {
    entries,
    puts: [],
    async match(url) {
      const bytes = entries.get(String(url));
      return bytes ? new Response(bytes.slice()) : undefined;
    },
    async put(url, response) {
      assert.ok(response instanceof Response);
      this.puts.push(String(url));
      entries.set(String(url), new Uint8Array(await response.arrayBuffer()));
    },
    async delete(url) {
      return entries.delete(String(url));
    },
  };
}

const edited = (fn) => {
  const set = tinySet();
  fn(set.manifest, set.files);
  return set;
};

test('parseManifest accepts the synthetic set and indexes it', () => {
  const { byName, counts } = parseManifest(tinySet().manifest);
  assert.deepEqual(counts, { checkpoint: 2, derived: 1, quant_scale: 1 });
  assert.equal(byName.get('w').cols_padded, 4);
});

test('parseManifest rejects malformed manifests', () => {
  const cases = [
    [(m) => { m.format = 'something/else'; }, /format/],
    [(m) => { m.shards = []; }, /no shards/],
    [(m) => { m.tensors = []; }, /no tensors/],
    [(m) => { delete m.accounting; }, /accounting/],
    [(m) => { m.shards[1].file = '../evil.bin'; }, /bad file name/],
    [(m) => { m.shards[1].file = 'tiny-000.bin'; }, /duplicate file/],
    [(m) => { m.shards[0].sha256 = 'abc'; }, /bad sha256/],
    [(m) => { m.shard_limit_bytes = 16; }, /shard limit/],
    [(m) => { m.total_bytes = 33; }, /total_bytes/],
    [(m) => { m.tensors[2].name = 'w'; }, /duplicate tensor name/],
    [(m) => { m.tensors[2].dtype = 'float64'; }, /unknown dtype/],
    [(m) => { m.tensors[2].shard = 2; }, /bad shard index/],
    [(m) => { m.tensors[2].bytes = 8; }, /byte length does not match shape/],
    [(m) => { m.tensors[0].cols_padded = 2; }, /bad cols_padded/],
    [(m) => { m.tensors[3].offset = 2; }, /4-byte aligned/],
    [(m) => { m.tensors[3].offset = 4; }, /past the end/],
    [(m) => { m.tensors[2].offset = 12; }, /overlaps/],
    [(m) => { delete m.tensors[0].quant; }, /per_row_symmetric/],
    [(m) => { m.tensors[0].quant.scale = 'nope'; }, /missing scale tensor/],
    [(m) => { m.tensors[1].shape = [1]; m.tensors[1].bytes = 4; }, /scale shape mismatch/],
    [(m) => { m.tensors[2].quant = { scheme: 'per_row_symmetric', scale: 'w#scale' }; }, /quant block/],
    [(m) => { m.tensors[3].source = 'mystery'; }, /unknown source/],
    [(m) => { m.accounting.exported = 3; }, /accounting.exported/],
    [(m) => { m.accounting.source_tensors = 4; }, /unaccounted/],
    [(m) => { m.accounting.unaccounted = 1; }, /unaccounted/],
    [(m) => { m.accounting.source_derived[0].as = 'derived.gone'; }, /derived as missing/],
  ];
  for (const [edit, pattern] of cases) {
    assert.throws(() => parseManifest(edited(edit).manifest), pattern, String(edit));
  }
  assert.throws(() => parseManifest(null), /not an object/);
});

test('loadWeights: decodes tensors, reads each body once, never clones', async () => {
  const { fetchImpl, log } = memoryFetch(tinySet());
  const progress = [];
  const store = await loadWeights(BASE, { fetchImpl, onProgress: (p) => progress.push(p) });
  assert.deepEqual(log.urls.sort(), ['manifest.json', 'tiny-000.bin', 'tiny-001.bin'].map((f) => BASE + f));
  assert.equal(log.bodyReads, 3);
  assert.equal(log.clones, 0);
  assert.equal(progress.length, 2);
  assert.deepEqual(
    { ...progress[1], file: null },
    { file: null, bytes: progress[1].bytes, loadedBytes: 32, totalBytes: 32, loadedShards: 2, totalShards: 2, fromCache: false },
  );

  assert.equal(store.model, 'tiny');
  assert.equal(store.precision, 'int8');
  assert.deepEqual(store.config, { hello: 'world' });
  assert.deepEqual(store.names().sort(), ['b', 'derived.table', 'w']);
  assert.equal(store.has('w#scale'), false);
  assert.throws(() => store.get('w#scale'), /no tensor named/);
  assert.throws(() => store.get('missing'), /no tensor named/);

  const w = store.get('w');
  assert.equal(w.dtype, 'int8');
  assert.deepEqual([w.rows, w.cols, w.colsPadded], [2, 3, 4]);
  assert.ok(w.data instanceof Int8Array);
  assert.deepEqual([...w.scale], [0.5, 0.25]);
  assert.deepEqual([...dequantizeRows(w.data, w.scale, 2, 3, 4)], [0.5, -1, 1.5, 31.75, -31.75, 1.25]);
  assert.deepEqual([...toFloat32(w)], [0.5, -1, 1.5, 31.75, -31.75, 1.25]);
  const b = store.get('b');
  assert.equal(b.dtype, 'float32');
  assert.equal(b.storedDtype, 'float16');
  assert.deepEqual([...b.data], [1, -2]);
  assert.deepEqual([...store.get('derived.table').data], [1.5, -2.5, 3.5]);

  // y = s_r * sum(q x) + b_r on the padded int8 rows
  assert.deepEqual([...linear(w, Float64Array.from([1, 2, 3, -1, 0, 1]), 2, b.data)], [4, -30, 2, -32.5]);
});

test('WeightStore binding report: orphans and double binds', async () => {
  const store = await loadWeights(BASE, { fetchImpl: memoryFetch(tinySet()).fetchImpl });
  assert.deepEqual(store.bindingReport(), { total: 3, bound: 0, orphans: ['w', 'b', 'derived.table'], doubleBinds: [] });
  store.get('w');
  store.get('w');
  store.get('b');
  store.peek('derived.table'); // peeking is not binding
  assert.deepEqual(store.bindingReport(), { total: 3, bound: 2, orphans: ['derived.table'], doubleBinds: ['w'] });
  assert.throws(() => store.assertFullyBound(), /1 of 3 tensors unbound \[derived.table\], 1 bound twice \[w\]/);
  store.resetBindings();
  for (const name of store.names()) store.get(name);
  store.assertFullyBound();
});

test('loadWeights: SHA-256 mismatch, size mismatch and HTTP errors reject', async () => {
  const corrupt = edited((m, files) => { files['tiny-001.bin'][0] ^= 1; });
  await assert.rejects(loadWeights(BASE, { fetchImpl: memoryFetch(corrupt).fetchImpl }), /SHA-256 mismatch: tiny-001.bin/);

  const truncated = edited((m, files) => { files['tiny-000.bin'] = files['tiny-000.bin'].slice(0, 16); });
  await assert.rejects(loadWeights(BASE, { fetchImpl: memoryFetch(truncated).fetchImpl }), /size mismatch: tiny-000.bin is 16 bytes, manifest says 20/);

  const missing = edited((m, files) => { delete files['tiny-001.bin']; });
  await assert.rejects(loadWeights(BASE, { fetchImpl: memoryFetch(missing).fetchImpl }), /tiny-001.bin: HTTP 404/);

  await assert.rejects(loadWeights('https://weights.test/other/', { fetchImpl: memoryFetch(tinySet()).fetchImpl }), /manifest.json: HTTP 404/);
  await assert.rejects(loadWeights(BASE, { fetchImpl: null }), /no fetch implementation/);

  // a corrupt shard is never written to the cache
  const cache = memoryCache();
  await assert.rejects(loadWeights(BASE, { fetchImpl: memoryFetch(corrupt).fetchImpl, cache }), /SHA-256 mismatch/);
  assert.equal(cache.entries.has(`${BASE}tiny-001.bin`), false);
});

test('loadWeights: cache is filled with verified bytes, then served from', async () => {
  const cache = memoryCache();
  const first = memoryFetch(tinySet());
  await loadWeights(BASE, { fetchImpl: first.fetchImpl, cache });
  assert.deepEqual(cache.puts.sort(), [`${BASE}tiny-000.bin`, `${BASE}tiny-001.bin`]);
  assert.equal(first.log.clones, 0);
  assert.deepEqual([...cache.entries.get(`${BASE}tiny-001.bin`)], [...tinySet().files['tiny-001.bin']]);

  const second = memoryFetch(tinySet());
  const progress = [];
  const store = await loadWeights(BASE, { fetchImpl: second.fetchImpl, cache, onProgress: (p) => progress.push(p) });
  assert.deepEqual(second.log.urls, [`${BASE}manifest.json`]); // shards came from the cache
  assert.ok(progress.every((p) => p.fromCache));
  assert.deepEqual([...store.get('derived.table').data], [1.5, -2.5, 3.5]);

  // a corrupted cache entry is detected, dropped and refetched
  cache.entries.get(`${BASE}tiny-000.bin`)[3] ^= 0xff;
  cache.puts.length = 0;
  const third = memoryFetch(tinySet());
  const again = await loadWeights(BASE, { fetchImpl: third.fetchImpl, cache });
  assert.deepEqual(third.log.urls.sort(), [`${BASE}manifest.json`, `${BASE}tiny-000.bin`]);
  assert.deepEqual(cache.puts, [`${BASE}tiny-000.bin`]);
  assert.deepEqual([...again.get('w').data], [1, -2, 3, 0, 127, -127, 5, 0]);
});

test('loadWeights: at most `concurrency` shards in flight', async () => {
  const set = tinySet();
  // split the float table into 8 one-shard tensors
  const extra = [];
  for (let i = 0; i < 8; i++) {
    const bytes = new Uint8Array(new Float32Array([i]).buffer);
    const file = `extra-${i}.bin`;
    set.files[file] = bytes;
    set.manifest.shards.push({ file, bytes: 4, sha256: sha(bytes) });
    extra.push({ name: `derived.e${i}`, dtype: 'float32', shape: [1], source: 'derived', shard: 2 + i, offset: 0, bytes: 4 });
  }
  set.manifest.tensors.push(...extra);
  set.manifest.total_bytes += 32;
  set.manifest.accounting.derived_tensors += 8;

  for (const concurrency of [1, 3]) {
    const { fetchImpl, log } = memoryFetch(set, { delay: 2 });
    const store = await loadWeights(BASE, { fetchImpl, concurrency });
    assert.equal(log.urls.length, 11);
    assert.equal(log.maxInFlight, concurrency);
    assert.equal(store.get('derived.e7').data[0], 7);
  }
  const { fetchImpl, log } = memoryFetch(set, { delay: 2 });
  await loadWeights(BASE, { fetchImpl }); // default
  assert.equal(log.maxInFlight, 3);
});

const MODELS = {
  esm2: { Model: Esm2Reference, total: 532, int8: 198 },
  idpfold2: { Model: IdpFold2Reference, total: 798, int8: 370 },
};

for (const [key, { Model, total, int8 }] of Object.entries(MODELS)) {
  const name = WEIGHTS[key];
  test(`${name}: every tensor is bound exactly once (0 orphans, 0 double-binds)`, { skip: skipUnless({ weights: [name] }) }, async () => {
    const store = await loadStore(name);
    assert.equal(store.precision, 'int8');
    store.resetBindings();
    new Model(store);
    const report = store.bindingReport();
    assert.deepEqual(report.orphans, []);
    assert.deepEqual(report.doubleBinds, []);
    assert.equal(report.total, total);
    assert.equal(report.bound, total);
    store.assertFullyBound();

    const acc = store.manifest.accounting;
    assert.equal(total, acc.exported + acc.derived_tensors);
    assert.equal(store.names().filter((n) => store.peek(n).dtype === 'int8').length, int8);
    assert.equal(acc.scale_tensors, int8);
    assert.equal(acc.unaccounted, 0);

    // a second model over the same store would double-bind everything
    new Model(store);
    assert.equal(store.bindingReport().doubleBinds.length, total);
    store.resetBindings();
  });
}
