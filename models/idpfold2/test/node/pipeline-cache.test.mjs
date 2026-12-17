import assert from 'node:assert/strict';
import { test } from 'node:test';

import { PipelineCache, pipelineKey, stableJson } from '../../src/gpu/pipeline-cache.js';

// Records what the cache asks of the device; no WebGPU needed.
function fakeDevice() {
  const device = {
    modules: [],
    pipelines: [],
    createShaderModule(descriptor) {
      const module = { descriptor };
      device.modules.push(module);
      return module;
    },
    createComputePipeline(descriptor) {
      const pipeline = { descriptor };
      device.pipelines.push(pipeline);
      return pipeline;
    },
  };
  return device;
}

const matmul = { name: 'matmul', source: (defines) => `// fmt=${defines.fmt} act=${defines.act ?? 'none'}` };

test('stableJson ignores key order and rejects values that cannot key a pipeline', () => {
  assert.equal(stableJson({ b: 1, a: [2, { d: 3, c: 4 }] }), stableJson({ a: [2, { c: 4, d: 3 }], b: 1 }));
  assert.equal(stableJson({ a: 1, b: undefined }), stableJson({ a: 1 }));
  assert.notEqual(stableJson({ a: 1 }), stableJson({ a: '1' }));
  assert.throws(() => stableJson({ a: NaN }), /non-finite/);
  assert.throws(() => stableJson([undefined]), /undefined/);
});

test('the key carries the kernel name, the defines and the override constants', () => {
  const key = pipelineKey('matmul', { fmt: 'i8x4' }, { K4: 320, R: 1280 });
  assert.equal(key, 'matmul|{"fmt":"i8x4"}|{"K4":320,"R":1280}');
  assert.equal(key, pipelineKey('matmul', { fmt: 'i8x4' }, { R: 1280, K4: 320 }));
  assert.notEqual(key, pipelineKey('matmul2', { fmt: 'i8x4' }, { K4: 320, R: 1280 }));
  assert.notEqual(key, pipelineKey('matmul', { fmt: 'f16x2' }, { K4: 320, R: 1280 }));
  assert.notEqual(key, pipelineKey('matmul', { fmt: 'i8x4' }, { K4: 96, R: 1280 }));
  assert.notEqual(key, pipelineKey('matmul', { fmt: 'i8x4' }, { K4: 320, R: 384 }));
  assert.throws(() => pipelineKey('', {}, {}), /bad kernel name/);
  assert.throws(() => pipelineKey('a|b', {}, {}), /bad kernel name/);
});

test('a pipeline is reused only for the same name, defines and overrides', () => {
  const device = fakeDevice();
  const cache = new PipelineCache(device);
  const a = cache.get(matmul, { defines: { fmt: 'i8x4' }, overrides: { K4: 320, R: 1280 } });
  assert.equal(cache.get(matmul, { defines: { fmt: 'i8x4' }, overrides: { R: 1280, K4: 320 } }), a);
  assert.deepEqual([cache.hits, cache.misses], [1, 1]);

  // other specialization constants: a new pipeline, never the one compiled for another K4
  const b = cache.get(matmul, { defines: { fmt: 'i8x4' }, overrides: { K4: 96, R: 1280 } });
  const c = cache.get(matmul, { defines: { fmt: 'f16x2' }, overrides: { K4: 320, R: 1280 } });
  const d = cache.get({ ...matmul, name: 'matmul_b' }, { defines: { fmt: 'i8x4' }, overrides: { K4: 320, R: 1280 } });
  assert.equal(new Set([a, b, c, d]).size, 4);
  assert.deepEqual([cache.hits, cache.misses, cache.size], [1, 4, 4]);
  assert.equal(new Set(cache.keys()).size, 4);
  for (const key of cache.keys()) assert.match(key, /^matmul(_b)?\|\{"fmt":"(i8x4|f16x2)"\}\|\{"K4":\d+,"R":\d+\}$/);

  assert.ok(cache.has(matmul, { defines: { fmt: 'i8x4' }, overrides: { K4: 96, R: 1280 } }));
  assert.ok(!cache.has(matmul, { defines: { fmt: 'i8x4' }, overrides: { K4: 97, R: 1280 } }));
});

test('overrides reach the device as constants; shader modules are shared per (name, defines)', () => {
  const device = fakeDevice();
  const cache = new PipelineCache(device);
  cache.get(matmul, { defines: { fmt: 'i8x4' }, overrides: { K4: 320, R: 1280 } });
  cache.get(matmul, { defines: { fmt: 'i8x4' }, overrides: { K4: 96, R: 384 } });
  cache.get(matmul, { defines: { fmt: 'i8x4', act: 'gelu' }, overrides: { K4: 96, R: 384 } });
  assert.deepEqual(device.pipelines.map((p) => p.descriptor.compute.constants), [
    { K4: 320, R: 1280 }, { K4: 96, R: 384 }, { K4: 96, R: 384 },
  ]);
  assert.equal(device.modules.length, 2);
  assert.equal(device.pipelines[0].descriptor.compute.module, device.pipelines[1].descriptor.compute.module);
  assert.notEqual(device.pipelines[1].descriptor.compute.module, device.pipelines[2].descriptor.compute.module);
  assert.equal(device.modules[1].descriptor.code, '// fmt=i8x4 act=gelu');
  assert.equal(device.pipelines[0].descriptor.label, pipelineKey('matmul', { fmt: 'i8x4' }, { K4: 320, R: 1280 }));
});

test('non-numeric overrides are refused; clear() empties the cache', () => {
  const cache = new PipelineCache(fakeDevice());
  assert.throws(() => cache.get(matmul, { defines: { fmt: 'f32' }, overrides: { K4: '320' } }), /override K4/);
  assert.throws(() => cache.get(matmul, { defines: { fmt: 'f32' }, overrides: { K4: Infinity } }), /override K4/);
  assert.equal(cache.size, 0);
  cache.get(matmul, { defines: { fmt: 'f32' }, overrides: { K4: 1 } });
  cache.clear();
  assert.equal(cache.size, 0);
  assert.ok(!cache.has(matmul, { defines: { fmt: 'f32' }, overrides: { K4: 1 } }));
});

test('compilationErrors reports error messages with their pipeline key', async () => {
  const device = fakeDevice();
  device.createShaderModule = (descriptor) => ({
    descriptor,
    getCompilationInfo: async () => ({ messages: [
      { type: 'warning', message: 'unused', lineNum: 1 },
      { type: 'error', message: 'bad literal', lineNum: 7 },
    ] }),
  });
  const cache = new PipelineCache(device);
  cache.get(matmul, { defines: { fmt: 'f32' }, overrides: { K4: 1 } });
  assert.deepEqual(await cache.compilationErrors(), [{ key: 'matmul|{"fmt":"f32"}', message: 'bad literal', line: 7 }]);
});
