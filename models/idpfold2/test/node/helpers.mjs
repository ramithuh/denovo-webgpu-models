// Shared by the node tests: a file-backed fetch for the weight loader, and fixture access.
// weights/ and the large fixtures are git-ignored, so tests skip when they are absent.
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';

import { loadWeights } from '../../src/weights/loader.js';

export const REPO = new URL('../../', import.meta.url);
export const WEIGHTS = { esm2: 'esm2-650m-int8', idpfold2: 'idpfold2-int8' };

/** fetch() over file: URLs, for injection into loadWeights. */
export async function fileFetch(url) {
  try {
    return new Response(await readFile(new URL(url)));
  } catch (err) {
    if (err.code === 'ENOENT') return new Response(null, { status: 404 });
    throw err;
  }
}

export const weightsUrl = (name) => new URL(`weights/${name}/`, REPO);
export const hasWeights = (name) => existsSync(new URL('manifest.json', weightsUrl(name)));
export const fixtureUrl = (file) => new URL(`test/fixtures/${file}`, REPO);
export const hasFixture = (stem) => existsSync(fixtureUrl(`${stem}.json`)) && existsSync(fixtureUrl(`${stem}.bin`));

/** `false` when everything needed is on disk, otherwise the skip reason. */
export function skipUnless({ weights = [], fixtures = [] }) {
  const missing = [
    ...weights.filter((w) => !hasWeights(w)).map((w) => `weights/${w}`),
    ...fixtures.filter((f) => !hasFixture(f)).map((f) => `test/fixtures/${f}`),
  ];
  return missing.length ? `not on disk: ${missing.join(', ')}` : false;
}

const stores = new Map();
/** Loads a weight set once per process through the real loader. */
export function loadStore(name) {
  if (!stores.has(name)) stores.set(name, loadWeights(weightsUrl(name), { fetchImpl: fileFetch }));
  return stores.get(name);
}

const TYPES = { float32: Float32Array, int32: Int32Array, uint8: Uint8Array };

/** Opens `<stem>.json` + `<stem>.bin`. `get(name)` returns a typed-array view, `shape(name)` its shape. */
export async function loadFixture(stem) {
  const meta = JSON.parse(await readFile(fixtureUrl(`${stem}.json`), 'utf8'));
  const bytes = await readFile(fixtureUrl(meta.bin.file));
  const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  const byName = new Map(meta.arrays.map((a) => [a.name, a]));
  const entry = (name) => {
    const a = byName.get(name);
    if (!a) throw new Error(`${stem}: no fixture array '${name}'`);
    return a;
  };
  return {
    meta,
    has: (name) => byName.has(name),
    shape: (name) => entry(name).shape,
    get(name) {
      const a = entry(name);
      const Type = TYPES[a.dtype];
      return new Type(buffer, a.offset, a.bytes / Type.BYTES_PER_ELEMENT);
    },
  };
}

export const stepName = (step, name) => `step${String(step).padStart(3, '0')}.${name}`;
