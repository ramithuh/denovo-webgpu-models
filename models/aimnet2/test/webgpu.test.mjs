/**
 * WebGPU engine vs upstream PyTorch, on a real GPU in headless Chromium.
 * Run under the GPU lock: flock /tmp/denovo-webgpu-gpu.lock node --test test/webgpu.test.mjs
 */
import assert from "node:assert/strict";
import test from "node:test";
import { runBrowser } from "./browser.mjs";
import { TOL, isMonotone, kabschRmsd, loadOracle, maxAbsDiff } from "./helpers.mjs";

const oracle = await loadOracle();
const names = Object.keys(oracle.molecules);
const result = await runBrowser("/test/webgpu-harness.js");
const sci = (x) => x.toExponential(2);

test("the browser harness completed", () => {
  assert.equal(result.ok, true, result.error);
});

test("runs on a hardware NVIDIA adapter, not a software fallback", () => {
  console.log(`[gpu] adapter ${JSON.stringify(result.adapter)} | ${result.userAgent}`);
  assert.equal(result.adapter.isFallbackAdapter, false);
  assert.ok(result.adapter.vendor.toLowerCase().includes("nvidia"), `vendor "${result.adapter.vendor}"`);
});

test("WGSL erf is accurate to 1e-7 on [-10, 10]", () => {
  const { x, erf } = oracle.erf;
  assert.ok(x.length > 4000 && Math.min(...x) <= -10 && Math.max(...x) >= 10);
  assert.equal(result.erf.length, x.length);
  const worst = maxAbsDiff(result.erf, erf);
  console.log(`[gpu] erf: max error ${sci(worst)} over ${x.length} points in [${Math.min(...x)}, ${Math.max(...x)}]`);
  assert.ok(worst <= 1e-7, `max erf error ${worst}`);
});

const report = [];
for (const name of names) {
  test(`WebGPU parity vs PyTorch: ${name} (member 0 and 4-member ensemble)`, () => {
    const ref = oracle.molecules[name];
    const N = ref.numbers.length;
    const { member0: r, ensemble: e, energyOnly } = result.parity[name];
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
    e.memberEnergies.forEach((energy, k) => assert.ok(Math.abs(energy - ref.members[k].energy) < TOL.memberEnergy, `${name}: member ${k} energy`));

    // the energy-only path skips the reverse pass and must give the very same energy
    assert.equal(energyOnly.forces, null);
    assert.equal(energyOnly.energy, r.energy);
    assert.deepEqual(energyOnly.charges, r.charges);
    report.push({ name, N, dE, dF, dq, eE, eS, eF, eq });
  });
}

test("WebGPU parity summary", () => {
  assert.equal(report.length, names.length);
  assert.ok(names.length >= 10);
  const max = (key) => Math.max(...report.map((r) => r[key]));
  for (const r of report) {
    console.log(
      `[gpu] ${r.name.padEnd(13)} N=${String(r.N).padStart(2)} | member 0: |dE| ${sci(r.dE)} eV, max|dF| ${sci(r.dF)} eV/A, max|dq| ${sci(r.dq)} e` +
        ` | ensemble: |dE| ${sci(r.eE)} eV, |d sigma_E| ${sci(r.eS)} eV, max|dF| ${sci(r.eF)} eV/A, max|dq| ${sci(r.eq)} e`,
    );
  }
  console.log(
    `[gpu] ${report.length} molecules | member 0: max|dE| ${sci(max("dE"))} eV, max|dF| ${sci(max("dF"))} eV/A, max|dq| ${sci(max("dq"))} e` +
      ` | ensemble: max|dE| ${sci(max("eE"))} eV, max|d sigma_E| ${sci(max("eS"))} eV, max|dF| ${sci(max("eF"))} eV/A, max|dq| ${sci(max("eq"))} e`,
  );
});

test("one queue.submit and one mapAsync per evaluation, single member or ensemble", () => {
  for (const name of names) {
    assert.deepEqual(result.roundTrips[name].member0, [1, 1], `${name} member 0`);
    assert.deepEqual(result.roundTrips[name].ensemble, [1, 1], `${name} ensemble`);
  }
});

test("buffers are reused across sizes; repeated and concurrent evaluations are deterministic", () => {
  const { aspirin, imatinib } = result.parity;
  assert.equal(result.reuse.repeatEnergy, aspirin.member0.energy);
  assert.deepEqual(result.reuse.repeatForces, aspirin.member0.forces);
  assert.deepEqual(result.reuse.concurrent, [aspirin.member0.energy, imatinib.member0.energy, aspirin.ensemble.energy]);
  assert.equal(result.reuse.noD3, 0);
  const { weightBytes, workBytes, gpuBytes, cachedSizes } = result.memory;
  // per member: 2,205,594 elements, of which the 64 float64 self-atomic energies stay on the CPU
  assert.equal(weightBytes, 4 * (2_205_594 - 64) * 4);
  assert.equal(gpuBytes, weightBytes + workBytes);
  assert.ok(cachedSizes.length <= 4 && new Set(cachedSizes).size === cachedSizes.length);
  console.log(`[gpu] memory: ${(weightBytes / 2 ** 20).toFixed(1)} MiB weights (4 members) + ${(workBytes / 2 ** 20).toFixed(1)} MiB work buffers for N in [${cachedSizes}]`);
});

test("invalid input fails loudly and leaves the engine usable", () => {
  const { errors } = result;
  assert.match(errors.iron, /unsupported element Z=26 at atom 0/);
  assert.match(errors.sodium, /unsupported element Z=11 at atom 0/);
  assert.match(errors.nan, /non-finite coordinate/);
  assert.match(errors.shape, /coords has 6 values but 3 atoms need 9/);
  assert.match(errors.overlap, /identical coordinates/);
  assert.match(errors.member, /member 7 are not loaded/);
  assert.equal(errors.afterError, result.parity.aspirin.member0.energy);
  assert.match(result.afterDestroy, /destroyed/);
});

for (const [name, ref] of Object.entries(oracle.relaxations)) {
  test(`WebGPU L-BFGS relaxes ${name} to the PyTorch minimum`, () => {
    const res = result.relax[name];
    const N = ref.numbers.length;
    const dE = Math.abs(res.energy - ref.relaxedEnergy);
    const rmsd = kabschRmsd(res.coords, ref.relaxedCoords, ref.numbers);
    console.log(
      `[gpu lbfgs] ${name}: ${res.steps} steps, ${res.evaluations} evaluations in ${res.ms.toFixed(0)} ms, fmax ${sci(res.fmax)} eV/A, ` +
        `E - E0 = ${res.deltaEnergy.toFixed(4)} eV, |E - E_torch| = ${sci(dE)} eV, heavy-atom RMSD = ${sci(rmsd)} A`,
    );
    assert.equal(res.converged, true, res.message);
    assert.ok(res.fmax < TOL.fmax, `fmax ${res.fmax}`);
    assert.ok(dE < TOL.relaxedEnergy, `|dE| = ${dE} eV`);
    assert.ok(rmsd < TOL.relaxedRmsd, `RMSD = ${rmsd} A`);
    assert.ok(isMonotone(res.trajectory, 2e-7 * N), "energy must not increase along the trajectory");
    assert.equal(res.trajectory.length, res.steps + 1);
    assert.ok(Math.abs(res.initialEnergy - ref.initialEnergy) < 1e-4);
  });
}

test("benchmark: ms per energy + forces evaluation (median after warm-up)", () => {
  assert.deepEqual(result.bench.map((b) => [b.molecule, b.atoms, b.members]), [["aspirin", 21, 1], ["aspirin", 21, 4], ["imatinib", 68, 1], ["imatinib", 68, 4]]);
  for (const b of result.bench) {
    assert.ok(b.iterations >= 10 && b.warmup >= 1);
    assert.ok(Number.isFinite(b.medianMs) && b.medianMs > 0);
    console.log(
      `[gpu bench] ${b.molecule} (N=${b.atoms}), ${b.members === 1 ? "member 0" : "4-member ensemble"}: ` +
        `median ${b.medianMs.toFixed(2)} ms/step (min ${b.minMs.toFixed(2)}, max ${b.maxMs.toFixed(2)}; ${b.iterations} iterations after ${b.warmup} warm-up)`,
    );
  }
});
