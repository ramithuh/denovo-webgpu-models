import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { erf } from "../src/common.js";
import { computeD3, createAimnet2CPU, createAimnet2Engine, loadManifest, loadWeights, MAX_SHARD_BYTES } from "../src/index.js";
import { SHADERS } from "../src/shaders/index.js";
import { renderShaderIndex } from "../scripts/sync_shaders.mjs";
import { ROOT, TOL, fsFetchShard, loadLocalWeights, loadOracle, maxAbsDiff } from "./helpers.mjs";

const oracle = await loadOracle();
const weights = await loadLocalWeights({ members: [0, 1, 2, 3] });
const engine = createAimnet2CPU(weights);
const names = Object.keys(oracle.molecules);
const input = (ref, extra = {}) => ({ numbers: ref.numbers, coords: ref.coords, charge: ref.charge, ...extra });

test("oracle covers at least 10 molecules and all 14 implemented elements", () => {
  assert.ok(names.length >= 10);
  const seen = new Set(names.flatMap((n) => oracle.molecules[n].numbers));
  assert.deepEqual([...seen].sort((a, b) => a - b), weights.implementedSpecies);
  assert.ok(names.some((n) => oracle.molecules[n].charge > 0) && names.some((n) => oracle.molecules[n].charge < 0));
});

test("weights manifest: strict accounting, shard limit, hashes", async () => {
  const manifest = await loadManifest({ fetchShard: fsFetchShard() });
  assert.equal(manifest.format, "aimnet2-webgpu-v1");
  assert.equal(manifest.ensemble_size, 4);
  assert.equal(manifest.elements_per_member, 2_205_594);
  assert.equal(manifest.total_elements, 8_822_376);
  for (const member of manifest.members) {
    const count = Object.values(member.tensors).reduce((s, t) => s + t.shape.reduce((a, b) => a * b, 1), 0);
    assert.equal(count, 2_205_594, member.name);
  }
  for (const [name, shard] of Object.entries(manifest.shards)) assert.ok(shard.bytes <= MAX_SHARD_BYTES, name);
  // a corrupted shard must be rejected
  const corrupt = async (file) => {
    const bytes = await fsFetchShard()(file);
    if (file === "member_0.bin") bytes[1000] ^= 0xff;
    return bytes;
  };
  await assert.rejects(loadWeights({ fetchShard: corrupt, members: [0] }), /SHA-256 verification/);
});

test("erf matches scipy to 1e-15", () => {
  let worst = 0;
  oracle.erf.x.forEach((x, i) => (worst = Math.max(worst, Math.abs(erf(x) - oracle.erf.erf[i]))));
  assert.ok(worst < 1e-15, `max erf error ${worst}`);
});

test("DFT-D3(BJ) matches upstream", () => {
  for (const name of names) {
    const ref = oracle.molecules[name];
    const d3 = computeD3({ numbers: ref.numbers, coords: ref.coords.flat(), table: weights.d3, params: weights.d3Params });
    assert.ok(Math.abs(d3.energy - ref.member0.d3) < 5e-6, `${name}: D3 energy off by ${Math.abs(d3.energy - ref.member0.d3)}`);
  }
});

const report = [];
for (const name of names) {
  test(`CPU parity vs PyTorch: ${name} (member 0 and 4-member ensemble)`, () => {
    const ref = oracle.molecules[name];
    const N = ref.numbers.length;
    const r = engine.evaluateSync(input(ref));
    const dE = Math.abs(r.energy - ref.member0.energy);
    const dF = maxAbsDiff(r.forces, ref.member0.forces.flat());
    const dq = maxAbsDiff(r.charges, ref.member0.charges);
    assert.ok(dE < TOL.energy(N), `${name}: |dE| = ${dE} eV`);
    assert.ok(Math.abs(r.energyNoSae - ref.member0.energyNoSae) < TOL.energy(N), `${name}: energyNoSae`);
    assert.ok(dF < TOL.forces, `${name}: max|dF| = ${dF} eV/A`);
    assert.ok(dq < TOL.charges, `${name}: max|dq| = ${dq} e`);
    assert.equal(r.energyStd, null);
    assert.equal(r.forcesStd, null);
    assert.deepEqual(r.membersUsed, [0]);
    assert.ok(Math.abs(r.charges.reduce((s, q) => s + q, 0) - ref.charge) < 1e-5, `${name}: charges sum to the total charge`);

    const e = engine.evaluateSync(input(ref, { ensemble: true }));
    const eE = Math.abs(e.energy - ref.ensemble.energy);
    const eS = Math.abs(e.energyStd - ref.ensemble.energyStd);
    const eF = maxAbsDiff(e.forces, ref.ensemble.forces.flat());
    const eq = maxAbsDiff(e.charges, ref.ensemble.charges);
    assert.ok(eE < TOL.energy(N), `${name}: ensemble |dE| = ${eE}`);
    assert.ok(eS < TOL.energyStd, `${name}: |d sigma_E| = ${eS}`);
    assert.ok(eF < TOL.forces, `${name}: ensemble max|dF| = ${eF}`);
    assert.ok(eq < TOL.charges, `${name}: ensemble max|dq| = ${eq}`);
    assert.ok(maxAbsDiff(e.forcesStd, ref.ensemble.forcesStd.flat()) < TOL.forcesStd, `${name}: forces std`);
    assert.ok(maxAbsDiff(e.chargesStd, ref.ensemble.chargesStd) < TOL.chargesStd, `${name}: charges std`);
    assert.deepEqual(e.membersUsed, [0, 1, 2, 3]);
    // Members 1-3 individually are an extra check with a looser bound: upstream sums the energy
    // in float32, which alone is worth ~1e-5 eV at imatinib size (float32 spacing at 128 eV is 1.5e-5 eV).
    e.perMember.forEach((m, k) => assert.ok(Math.abs(m.energy - ref.members[k].energy) < TOL.memberEnergy, `${name}: member ${k} energy`));
    report.push({ name, N, dE, dF, dq, eE, eS, eF, eq });
  });
}

test("CPU parity summary", () => {
  assert.equal(report.length, names.length);
  const max = (key) => Math.max(...report.map((r) => r[key]));
  console.log(
    `[cpu] ${report.length} molecules | member 0: max|dE| ${max("dE").toExponential(2)} eV, max|dF| ${max("dF").toExponential(2)} eV/A, max|dq| ${max("dq").toExponential(2)} e` +
      ` | ensemble: max|dE| ${max("eE").toExponential(2)} eV, max|d sigma_E| ${max("eS").toExponential(2)} eV, max|dF| ${max("eF").toExponential(2)} eV/A, max|dq| ${max("eq").toExponential(2)} e`,
  );
});

test("energy-only, D3-free and explicit-member evaluations are consistent", async () => {
  const ref = oracle.molecules.aspirin;
  const full = await engine.energyForces(input(ref));
  const eOnly = await engine.energy(input(ref));
  assert.equal(eOnly.forces, null);
  assert.equal(eOnly.energy, full.energy);
  const noD3 = await engine.evaluate(input(ref, { withD3: false }));
  assert.equal(noD3.components.d3, 0);
  assert.ok(Math.abs(noD3.energy + full.components.d3 - full.energy) < 1e-9);
  const { nn, sae, coulombLr, d3 } = full.components;
  assert.ok(Math.abs(nn + sae + coulombLr + d3 - full.energy) < 1e-8);
  const m2 = await engine.evaluate(input(ref, { members: [2] }));
  assert.ok(Math.abs(m2.energy - ref.members[2].energy) < TOL.energy(ref.numbers.length));
  // N x 3 and flat coordinates are the same input
  const flat = await engine.evaluate(input(ref, { coords: ref.coords.flat() }));
  assert.equal(flat.energy, full.energy);
});

test("forces are the negative gradient of the energy (central differences)", () => {
  const ref = oracle.molecules.halo_methane;
  const coords = Float64Array.from(ref.coords.flat());
  const f = engine.evaluateSync(input(ref, { coords })).forces;
  const h = 2e-3;
  for (const k of [0, 4, 8, 13]) {
    const plus = Float64Array.from(coords);
    const minus = Float64Array.from(coords);
    plus[k] += h;
    minus[k] -= h;
    const ep = engine.evaluateSync(input(ref, { coords: plus, forces: false })).energyNoSae;
    const em = engine.evaluateSync(input(ref, { coords: minus, forces: false })).energyNoSae;
    assert.ok(Math.abs(-(ep - em) / (2 * h) - f[k]) < 2e-3, `component ${k}: fd ${-(ep - em) / (2 * h)} vs analytic ${f[k]}`);
  }
});

test("invalid input fails loudly", async () => {
  const water = { numbers: [8, 1, 1], coords: [0, 0, 0, 0.96, 0, 0, -0.24, 0.93, 0], charge: 0 };
  assert.ok(Number.isFinite(engine.evaluateSync(water).energy));
  assert.throws(() => engine.evaluateSync({ ...water, numbers: [26, 1, 1] }), /unsupported element Z=26 at atom 0/);
  assert.throws(() => engine.evaluateSync({ ...water, numbers: [8, 11, 1] }), /unsupported element Z=11 at atom 1/);
  assert.throws(() => engine.evaluateSync({ ...water, coords: [0, 0, 0, NaN, 0, 0, -0.24, 0.93, 0] }), /non-finite coordinate/);
  assert.throws(() => engine.evaluateSync({ ...water, coords: [0, 0, 0, Infinity, 0, 0, -0.24, 0.93, 0] }), /non-finite coordinate/);
  assert.throws(() => engine.evaluateSync({ ...water, coords: [0, 0, 0, 0.96, 0, 0] }), /coords has 6 values/);
  assert.throws(() => engine.evaluateSync({ ...water, coords: [0, 0, 0, 0, 0, 0, -0.24, 0.93, 0] }), /identical coordinates/);
  assert.throws(() => engine.evaluateSync({ ...water, charge: NaN }), /total charge/);
  assert.throws(() => engine.evaluateSync({ numbers: [], coords: [] }), /non-empty/);
  await assert.rejects(engine.evaluate({ ...water, numbers: [26, 1, 1] }), /unsupported element Z=26/);

  const single = createAimnet2CPU(await loadLocalWeights({ members: [0] }));
  assert.throws(() => single.evaluateSync({ ...water, ensemble: true }), /member 1 are not loaded/);
  assert.throws(() => single.evaluateSync({ ...water, members: [3] }), /member 3 are not loaded/);
  single.destroy();
  assert.throws(() => single.evaluateSync(water), /destroyed/);
});

test("createAimnet2Engine: backend selection never falls back silently", async () => {
  assert.equal((await createAimnet2Engine(weights, { backend: "cpu" })).backend, "cpu");
  assert.equal((await createAimnet2Engine(weights)).backend, "cpu"); // Node has no navigator.gpu
  await assert.rejects(createAimnet2Engine(weights, { backend: "webgpu" }), /WebGPU is not available/);
  await assert.rejects(createAimnet2Engine(weights, { backend: "cuda" }), /unknown backend/);
});

test("src/shaders/index.js is byte-identical to the .wgsl sources", async () => {
  assert.equal(await readFile(`${ROOT}src/shaders/index.js`, "utf8"), await renderShaderIndex(), "run: node scripts/sync_shaders.mjs");
  const files = Object.keys(SHADERS);
  assert.ok(files.length >= 16);
  for (const name of files) {
    assert.equal(SHADERS[name], await readFile(`${ROOT}src/shaders/${name}.wgsl`, "utf8"), `${name}.wgsl`);
    // Naga rejects a binary minus directly followed by a negative literal.
    assert.doesNotMatch(SHADERS[name], /[-+*/]\s*-\s*\d/, `${name}.wgsl: write "a - (-1.0)" or "a + 1.0"`);
  }
});
