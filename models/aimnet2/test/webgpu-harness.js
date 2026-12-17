/**
 * Browser side of the WebGPU test: runs inside headless Chromium (see browser.mjs) and
 * returns plain numbers; every assertion lives in webgpu.test.mjs.
 */
import { createAimnet2WebGPU, loadWeights, minimize } from "../src/index.js";
import { SHADERS } from "../src/shaders/index.js";

const log = (line) => fetch("/log", { method: "POST", body: line });
const median = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length % 2 ? s[(s.length - 1) / 2] : 0.5 * (s[s.length / 2 - 1] + s[s.length / 2]);
};
const input = (ref, extra = {}) => ({ numbers: ref.numbers, coords: ref.coords.flat(), charge: ref.charge, ...extra });
const message = async (promise) => {
  try {
    await promise;
    return null;
  } catch (error) {
    return error.message;
  }
};

/** Evaluate the WGSL erf on the GPU for every x of the oracle table. */
async function gpuErf(device, xs) {
  const n = xs.length;
  const code = `${SHADERS.common}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < arrayLength(&A)) { P[id.x] = erf(A[id.x]); }
}`;
  const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" } });
  const a = device.createBuffer({ size: 4 * n, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const p = device.createBuffer({ size: 4 * n, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const out = device.createBuffer({ size: 4 * n, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(a, 0, Float32Array.from(xs));
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 2, resource: { buffer: a } },
      { binding: 3, resource: { buffer: p } },
    ],
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(Math.ceil(n / 64));
  pass.end();
  encoder.copyBufferToBuffer(p, 0, out, 0, 4 * n);
  device.queue.submit([encoder.finish()]);
  await out.mapAsync(GPUMapMode.READ);
  const values = Array.from(new Float32Array(out.getMappedRange()));
  out.unmap();
  for (const buffer of [a, p, out]) buffer.destroy();
  return values;
}

const pick = (r) => ({
  energy: r.energy,
  energyNoSae: r.energyNoSae,
  energyStd: r.energyStd,
  forces: Array.from(r.forces),
  forcesStd: r.forcesStd ? Array.from(r.forcesStd) : null,
  charges: Array.from(r.charges),
  chargesStd: r.chargesStd ? Array.from(r.chargesStd) : null,
  membersUsed: r.membersUsed,
  memberEnergies: r.perMember.map((m) => m.energy),
});

export async function run() {
  const oracle = await (await fetch("/test/fixtures/oracle.json")).json();
  const weights = await loadWeights({ baseUrl: "/weights", members: [0, 1, 2, 3] });
  const engine = await createAimnet2WebGPU(weights);
  const { device } = engine;
  const adapter = engine.adapterInfo();
  await log(`adapter: ${JSON.stringify(adapter)}`);

  // Count GPU round trips: an evaluation must cost exactly one submit and one mapAsync.
  const counts = { submit: 0, mapAsync: 0 };
  const submit = device.queue.submit.bind(device.queue);
  device.queue.submit = (buffers) => (counts.submit++, submit(buffers));
  const mapAsync = GPUBuffer.prototype.mapAsync;
  GPUBuffer.prototype.mapAsync = function (...args) {
    counts.mapAsync++;
    return mapAsync.apply(this, args);
  };

  const erf = await gpuErf(device, oracle.erf.x);
  counts.submit = counts.mapAsync = 0;

  // ---- parity inputs ----
  const parity = {};
  const roundTrips = {};
  for (const [name, ref] of Object.entries(oracle.molecules)) {
    const before = { ...counts };
    const member0 = await engine.evaluate(input(ref));
    const afterOne = { ...counts };
    const ensemble = await engine.evaluate(input(ref, { ensemble: true }));
    const energyOnly = await engine.energy(input(ref));
    roundTrips[name] = {
      member0: [afterOne.submit - before.submit, afterOne.mapAsync - before.mapAsync],
      ensemble: [counts.submit - afterOne.submit - 1, counts.mapAsync - afterOne.mapAsync - 1],
    };
    parity[name] = { member0: pick(member0), ensemble: pick(ensemble), energyOnly: { energy: energyOnly.energy, forces: energyOnly.forces, charges: Array.from(energyOnly.charges) } };
  }

  // ---- buffer reuse: interleave sizes, concurrent calls, repeated evaluations ----
  const asp = oracle.molecules.aspirin;
  const ima = oracle.molecules.imatinib;
  const again = await engine.evaluate(input(asp));
  const concurrent = await Promise.all([engine.evaluate(input(asp)), engine.evaluate(input(ima)), engine.evaluate(input(asp, { ensemble: true }))]);
  const reuse = {
    repeatEnergy: again.energy,
    repeatForces: Array.from(again.forces),
    concurrent: concurrent.map((r) => r.energy),
    noD3: (await engine.evaluate(input(asp, { withD3: false }))).components.d3,
    memory: engine.memoryUsage(),
  };

  // ---- loud failures ----
  const errors = {
    iron: await message(engine.evaluate({ numbers: [26, 1], coords: [0, 0, 0, 0, 0, 1.5] })),
    sodium: await message(engine.evaluate({ numbers: [11, 17], coords: [0, 0, 0, 0, 0, 2.4] })),
    nan: await message(engine.evaluate({ numbers: [8, 1, 1], coords: [0, 0, 0, NaN, 0, 0, 0, 1, 0] })),
    shape: await message(engine.evaluate({ numbers: [8, 1, 1], coords: [0, 0, 0, 1, 0, 0] })),
    overlap: await message(engine.evaluate({ numbers: [8, 1, 1], coords: [0, 0, 0, 0, 0, 0, 0, 1, 0] })),
    member: await message(engine.evaluate(input(asp, { members: [7] }))),
    afterError: (await engine.evaluate(input(asp))).energy,
  };

  // ---- geometry optimisation on the GPU ----
  const relax = {};
  for (const [name, ref] of Object.entries(oracle.relaxations)) {
    const t0 = performance.now();
    const res = await minimize(engine, { numbers: ref.numbers, coords: ref.initialCoords.flat(), charge: ref.charge }, { method: "lbfgs", maxForceTol: 1e-3, maxSteps: 1000 });
    relax[name] = {
      steps: res.steps,
      evaluations: res.evaluations,
      converged: res.converged,
      message: res.message,
      fmax: res.fmax,
      energy: res.energy,
      energyNoSae: res.energyNoSae,
      initialEnergy: res.initialEnergy,
      deltaEnergy: res.deltaEnergy,
      coords: Array.from(res.coords),
      trajectory: res.trajectory.map((f) => f.energyNoSae),
      ms: performance.now() - t0,
    };
    await log(`lbfgs ${name}: ${res.steps} steps, fmax ${res.fmax.toExponential(2)}`);
  }

  // ---- benchmark: wall time of one energy + forces evaluation (= one optimiser step) ----
  const WARMUP = 5;
  const ITERATIONS = 30;
  const bench = [];
  for (const name of ["aspirin", "imatinib"]) {
    for (const ensemble of [false, true]) {
      const args = input(oracle.molecules[name], { ensemble });
      for (let k = 0; k < WARMUP; k++) await engine.evaluate(args);
      const times = [];
      for (let k = 0; k < ITERATIONS; k++) {
        const t0 = performance.now();
        await engine.evaluate(args);
        times.push(performance.now() - t0);
      }
      const row = { molecule: name, atoms: args.numbers.length, members: ensemble ? 4 : 1, warmup: WARMUP, iterations: ITERATIONS, medianMs: median(times), minMs: Math.min(...times), maxMs: Math.max(...times) };
      bench.push(row);
      await log(`bench ${JSON.stringify(row)}`);
    }
  }

  const memory = engine.memoryUsage();
  engine.destroy();
  const afterDestroy = await message(engine.evaluate(input(asp)));
  return { adapter, erf, parity, roundTrips, reuse, errors, relax, bench, memory, afterDestroy, userAgent: navigator.userAgent };
}
