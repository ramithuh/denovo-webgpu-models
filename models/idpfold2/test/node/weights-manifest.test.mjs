// Checks the exported weight sets from Node, independently of the Python verifier.
// weights/ is git-ignored, so a set that has not been exported is skipped, not failed.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';

const SHARD_LIMIT = 25 * 1024 * 1024;
const ITEM_BYTES = { int8: 1, float16: 2, float32: 4 };
const SETS = {
  'idpfold2-int8': { source: 794, exported: 794, derived: 0, excluded: 0 },
  'esm2-650m-int8': { source: 570, exported: 531, derived: 33, excluded: 6 },
};

for (const [name, expected] of Object.entries(SETS)) {
  const dir = new URL(`../../weights/${name}/`, import.meta.url);
  const skip = existsSync(new URL('manifest.json', dir)) ? false : 'not exported';

  test(`${name}: shards, byte ranges and accounting`, { skip }, async () => {
    const manifest = JSON.parse(await readFile(new URL('manifest.json', dir), 'utf8'));
    assert.equal(manifest.format, 'idpfold2-webgpu/weights/1');

    for (const shard of manifest.shards) {
      const bytes = await readFile(new URL(shard.file, dir));
      assert.equal(bytes.length, shard.bytes, shard.file);
      assert.ok(bytes.length <= SHARD_LIMIT, `${shard.file} exceeds 25 MiB`);
      assert.equal(createHash('sha256').update(bytes).digest('hex'), shard.sha256, shard.file);
    }

    const ends = manifest.shards.map(() => 0);
    const byOffset = [...manifest.tensors].sort((a, b) => a.shard - b.shard || a.offset - b.offset);
    for (const t of byOffset) {
      const shape = [...t.shape];
      if (t.cols_padded) shape[shape.length - 1] = t.cols_padded;
      assert.equal(t.bytes, shape.reduce((a, b) => a * b, 1) * ITEM_BYTES[t.dtype], t.name);
      assert.equal(t.offset % 4, 0, `${t.name}: unaligned`);
      assert.ok(t.offset >= ends[t.shard], `${t.name}: overlap`);
      ends[t.shard] = t.offset + t.bytes;
      assert.ok(ends[t.shard] <= manifest.shards[t.shard].bytes, `${t.name}: out of bounds`);
    }

    const acc = manifest.accounting;
    const exported = manifest.tensors.filter((t) => t.source === 'checkpoint').length;
    assert.deepEqual(
      { source: acc.source_tensors, exported, derived: acc.source_derived.length, excluded: acc.excluded.length },
      expected,
    );
    assert.equal(acc.source_tensors - exported - acc.source_derived.length - acc.excluded.length, 0);
    assert.equal(acc.unaccounted, 0);
  });
}
