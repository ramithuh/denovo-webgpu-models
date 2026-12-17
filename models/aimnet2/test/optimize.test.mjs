import assert from "node:assert/strict";
import test from "node:test";
import { createAimnet2CPU, minimize } from "../src/index.js";
import { TOL, isMonotone, kabschRmsd, loadLocalWeights, loadOracle } from "./helpers.mjs";

const oracle = await loadOracle();
const engine = createAimnet2CPU(await loadLocalWeights({ members: [0] }));
const start = (r) => ({ numbers: r.numbers, coords: r.initialCoords.flat(), charge: r.charge });

// The PyTorch reference structures were relaxed to fmax < 1e-4 eV/A. Reproducing their energy
// to 1e-4 eV and geometry to 0.01 A needs a tighter force threshold than the 0.01 eV/A
// default (soft torsions move a lot for very little energy), hence maxForceTol = 1e-3 here.
const TIGHT = { maxForceTol: 1e-3, maxSteps: 1000 };
const CASES = [
  ["lbfgs", "halo_methane_distorted"],
  ["lbfgs", "acetate_distorted"],
  ["lbfgs", "aspirin_distorted"],
  ["fire", "halo_methane_distorted"],
  ["fire", "acetate_distorted"],
];

for (const [method, name] of CASES) {
  test(`${method} relaxes ${name} to the PyTorch minimum`, async () => {
    const ref = oracle.relaxations[name];
    const N = ref.numbers.length;
    const res = await minimize(engine, start(ref), { method, ...TIGHT });
    const dE = Math.abs(res.energy - ref.relaxedEnergy);
    const rmsd = kabschRmsd(res.coords, ref.relaxedCoords, ref.numbers);
    console.log(
      `[cpu ${method}] ${name}: ${res.steps} steps, ${res.evaluations} evaluations, fmax ${res.fmax.toExponential(2)} eV/A, ` +
        `E - E0 = ${res.deltaEnergy.toFixed(4)} eV, |E - E_torch| = ${dE.toExponential(2)} eV, heavy-atom RMSD = ${rmsd.toExponential(2)} A`,
    );
    assert.equal(res.converged, true, res.message);
    assert.ok(res.fmax < TOL.fmax, `fmax ${res.fmax}`);
    assert.ok(dE < TOL.relaxedEnergy, `|dE| = ${dE} eV`);
    assert.ok(Math.abs(res.energyNoSae - ref.relaxedEnergyNoSae) < TOL.relaxedEnergy);
    assert.ok(rmsd < TOL.relaxedRmsd, `RMSD = ${rmsd} A`);
    // monotone energy decrease (up to the documented float32 noise allowance of 2e-7 eV/atom)
    assert.ok(isMonotone(res.trajectory.map((f) => f.energyNoSae), 2e-7 * N), "energy must not increase along the trajectory");
    assert.ok(res.deltaEnergy < -0.5, "the distorted start is far above the minimum");
    assert.ok(Math.abs(res.initialEnergy - ref.initialEnergy) < 1e-4);
    assert.equal(res.trajectory.length, res.steps + 1);
    assert.equal(res.trajectory.at(-1).energy, res.energy);
    assert.equal(res.forces.length, 3 * N);
    assert.equal(res.charges.length, N);
  });
}

test("default options: L-BFGS converges to fmax < 0.01 eV/A within 200 steps, strictly downhill", async () => {
  for (const name of ["halo_methane_distorted", "acetate_distorted"]) {
    const ref = oracle.relaxations[name];
    const res = await minimize(engine, start(ref));
    assert.equal(res.method, "lbfgs");
    assert.equal(res.converged, true);
    assert.ok(res.fmax < 0.01 && res.steps <= 200);
    assert.ok(isMonotone(res.trajectory.map((f) => f.energyNoSae), 0), `${name}: strictly non-increasing`);
    assert.ok(Math.abs(res.energy - ref.relaxedEnergy) < 1e-3);
  }
});

test("minimize: step cap, early stop, already-converged input and bad options", async () => {
  const ref = oracle.relaxations.halo_methane_distorted;
  const capped = await minimize(engine, start(ref), { maxSteps: 3, maxStep: 0.01 });
  assert.equal(capped.converged, false);
  assert.equal(capped.steps, 3);
  assert.match(capped.message, /maxSteps/);
  for (let k = 1; k < capped.trajectory.length; k++) {
    const a = capped.trajectory[k - 1].coords;
    const b = capped.trajectory[k].coords;
    for (let i = 0; i < a.length; i += 3) assert.ok(Math.hypot(b[i] - a[i], b[i + 1] - a[i + 1], b[i + 2] - a[i + 2]) <= 0.01 + 1e-12);
  }
  const stopped = await minimize(engine, start(ref), { onStep: (frame) => frame.step < 2 });
  assert.equal(stopped.steps, 2);
  assert.match(stopped.message, /onStep/);
  const relaxed = await minimize(engine, { numbers: ref.numbers, coords: ref.relaxedCoords, charge: ref.charge });
  assert.equal(relaxed.steps, 0);
  assert.equal(relaxed.converged, true);
  assert.equal(relaxed.deltaEnergy, 0);
  await assert.rejects(minimize(engine, start(ref), { method: "newton" }), /unknown method/);
  await assert.rejects(minimize(engine, start(ref), { maxStep: 0 }), /maxStep must be positive/);
  await assert.rejects(minimize(engine, { numbers: [26, 1], coords: [0, 0, 0, 0, 0, 1.5] }), /unsupported element Z=26/);
});
