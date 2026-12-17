# aimnet2-webgpu

AIMNet2 (`wB97M-D3`, 4-member ensemble) in the browser: energies, analytic forces, partial
charges, ensemble uncertainty and geometry optimisation, on WebGPU or plain JavaScript.

- Zero dependencies, pure ESM, no build step.
- Two engines with the same API: `webgpu` (float32 WGSL) and `cpu` (readable reference).
- Matches upstream PyTorch to ~5e-6 eV in energy and ~1e-5 eV/Å in forces (see [Parity](#parity)).
- An independent re-implementation of the model by the Isayev Lab (MIT). The trained weights
  are exported from the official release and are **not** stored in this repository.

Supported elements: H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I. Molecules need explicit
hydrogens and a total charge. Units are eV, Å and e.

## Quickstart

```bash
# 1. export the weights once (needs numpy, and torch only to read the D3 table)
python scripts/export_aimnet2.py            # downloads the pinned upstream revision into ./weights
# or, from local copies:
python scripts/export_aimnet2.py --hf-dir /path/to/aimnet2-wb97m-d3 --d3-pt /path/to/dftd3_data.pt

# 2. run the tests (the WebGPU suite needs Chromium and a GPU)
npm run test:cpu
flock /tmp/denovo-webgpu-gpu.lock npm test
```

Serve the repository (or just `src/` and `weights/`) with any static file server, then:

```js
import { loadAIMNet2, parseSDF, minimize, writeSDF } from "./src/index.js";

const engine = await loadAIMNet2({ baseUrl: "./weights", members: [0, 1, 2, 3] });
const mol = parseSDF(sdfText);                       // explicit hydrogens, charge from the SDF

const r = await engine.evaluate({ ...mol, ensemble: true });
r.energy;      // eV (ensemble mean)
r.energyStd;   // eV (ensemble standard deviation)
r.forces;      // Float64Array(3N), eV/Å
r.charges;     // Float64Array(N), e

const relaxed = await minimize(engine, mol);         // L-BFGS on member 0
const sdfOut = writeSDF({ ...mol, coords: relaxed.coords });
engine.destroy();
```

In Node (no WebGPU) the same code runs on the CPU engine; pass a `fetchShard` callback that
reads the shard files (see `test/helpers.mjs`).

## API

### Loading

| function | purpose |
| --- | --- |
| `loadWeights({ baseUrl, members = [0], fetchShard, onProgress, verifyHash = true })` | download shards, verify size + SHA-256, check that every tensor is accounted for |
| `createAimnet2WebGPU(weights, { device?, requireHardware = true })` | WebGPU engine |
| `createAimnet2CPU(weights)` | pure-JS float64 reference engine (also has `evaluateSync`) |
| `createAimnet2Engine(weights, { backend = "auto" })` | WebGPU when `navigator.gpu` exists, otherwise CPU |
| `loadAIMNet2(options)` | `loadWeights` + `createAimnet2Engine` in one call |

Nothing falls back silently. If WebGPU exists but only offers a software adapter
(SwiftShader, llvmpipe, ...), creation throws unless you pass `requireHardware: false`.

### Engine

```js
const r = await engine.evaluate({
  numbers,           // atomic numbers, length N
  coords,            // flat 3N or N x 3, Å
  charge: 0,         // total molecular charge
  forces: true,      // false skips the reverse pass
  ensemble: false,   // true = all loaded members; default = member 0
  members: null,     // or an explicit list, e.g. [1, 3]
  withD3: true,
});
```

Result: `{ energy, energyNoSae, energyStd, forces, forcesStd, charges, chargesStd, components:
{ nn, sae, coulombLr, d3 }, membersUsed, perMember }`. The `*Std` fields are population standard
deviations over members and are `null` for a single member. `energyNoSae` is the energy
without the self-atomic energies; use it for energy differences.

Also: `engine.energy(input)`, `engine.energyForces(input)`, `engine.memoryUsage()`,
`engine.adapterInfo()` (WebGPU) and `engine.destroy()`.

Unsupported elements, wrong shapes, non-finite or coincident coordinates, members that were
not loaded and non-finite results all throw with a message naming the offending atom.

### Optimisation

```js
const res = await minimize(engine, mol, {
  method: "lbfgs",     // or "fire"
  maxSteps: 200,
  maxForceTol: 0.01,   // eV/Å on the largest atomic force
  maxStep: 0.2,        // Å, cap on any atom's displacement per step
  historySize: 10,
  ensemble: false,
  onStep: (frame) => {},   // return false to stop
});
```

Returns `{ coords, energy, energyNoSae, forces, charges, fmax, steps, converged, initialEnergy,
deltaEnergy, trajectory, evaluations, method, message }`.

L-BFGS uses Armijo backtracking on `energyNoSae`; FIRE rejects uphill steps. Both therefore
give a non-increasing energy trajectory, up to `energyNoise` (default 2e-7 eV per atom). That
allowance exists because the network energy is a sum of float32 terms: near the minimum the
real decrease per step is smaller than the rounding noise, and a strict test would stall.

The default `maxForceTol` of 0.01 eV/Å is a normal "relaxed" criterion. Floppy molecules can
still sit ~1e-3 eV and ~0.1 Å away from the true minimum at that point; use `1e-3` when you
need the minimum itself.

### Molecule I/O

`parseSDF`, `parseSDFAll`, `writeSDF`, `parseXYZ`, `writeXYZ`, `parsePDBLigand`, `writePDB`,
`validateExplicitHydrogens`. Molecules are plain objects:
`{ title, numbers, symbols, coords, charge, formalCharges, bonds, properties }`.

`validateExplicitHydrogens` is a heuristic. With bond information it flags atoms whose valence
is not filled; without bonds it can only warn when a molecule containing C, N or O has no
hydrogens at all.

## Architecture

```
src/
  constants.js   units, supported elements, D3 parameters
  loader.js      manifest + shard loading, SHA-256, strict tensor accounting
  common.js      model description shared by both engines, input validation, ensemble statistics
  cpu.js         reference engine: forward pass and hand-written reverse pass, float64
  d3.js          DFT-D3(BJ) energy and forces, float64
  webgpu.js      WebGPU engine: buffer layout, dispatch plan, readback
  shaders/*.wgsl one file per kernel; shaders/index.js is generated (npm run sync-shaders)
  optimize.js    L-BFGS and FIRE
  io.js          SDF / XYZ / PDB
scripts/
  export_aimnet2.py   upstream safetensors -> shards (bit-exact, verified on write)
  generate_oracle.py  PyTorch reference values -> test/fixtures/oracle.json
  fit_erf.py          generates the WGSL erf
  sync_shaders.mjs    *.wgsl -> shaders/index.js (tests check they are byte-identical)
```

**The model.** Radial Gaussians of the interatomic distances (5 Å cutoff) are combined with
atomic feature vectors and partial charges into scalar and vector convolutions. Three message
passes, each a small MLP, update features and charges; charges are rebalanced after passes one
and two so they sum to the molecular charge. A final MLP gives per-atom energies. Added on
top: self-atomic energies, a long-range Coulomb term between the predicted charges, and
DFT-D3(BJ) dispersion. `src/cpu.js` is the readable statement of all of this.

**WebGPU execution.** Each member's float32 tensors sit in one read-only storage buffer. All
activations and gradients for a given atom count live in one "arena" buffer, and pair
quantities in a pair table, so every kernel binds the same three storage buffers and one
uniform block. An evaluation is a fixed list of 30 forward and 26 reverse dispatches per
member. All members go into one command buffer, results are copied to one staging buffer,
and the evaluation costs **one `queue.submit` and one `mapAsync`**, reading back only
per-atom energies, per-atom Coulomb terms, charges and forces (6N floats per member).
DFT-D3 runs on the CPU in float64 while the GPU works. Buffers are cached per atom count
(four most recent sizes).

**Precision choices.**

- Per-atom energies are read back as float32 and summed in float64 together with the float64
  self-atomic energies, so the total (1e4–1e5 eV) does not lose digits.
- `erf` (for the exact GELU) is a division-free piecewise polynomial, accurate to 6.2e-8 on
  the GPU over [-10, 10]. Polynomials were chosen over a rational or `exp`-based form because
  WGSL only guarantees 2.5 ULP for division and worse for `exp`.
- Shaders avoid `a - -b` style literals so they pass both Dawn (Tint) and Naga.

## Parity

Reference: upstream AIMNet2 TorchScript models on CPU PyTorch, stored in
`test/fixtures/oracle.json`. Ten molecules (5–68 atoms) covering all 14 elements, a cation, an
anion and a zwitterion. Gates, for member 0 and for the 4-member ensemble:
`|ΔE| < max(1e-5, 2e-7·N)` eV, `max|ΔF| < 1e-4` eV/Å, `max|Δq| < 1e-5` e, `|Δσ_E| < 1e-5` eV.

Worst case over the ten molecules:

| engine | | \|ΔE\| (eV) | max\|ΔF\| (eV/Å) | max\|Δq\| (e) | \|Δσ_E\| (eV) |
| --- | --- | --- | --- | --- | --- |
| WebGPU (NVIDIA GB10, Chromium 153, Vulkan) | member 0 | 4.85e-6 | 8.38e-6 | 5.96e-7 | – |
| | ensemble | 5.51e-6 | 6.92e-6 | 3.09e-7 | 3.07e-6 |
| CPU (Node 22) | member 0 | 3.50e-6 | 8.84e-6 | 6.56e-7 | – |
| | ensemble | 2.19e-6 | 6.59e-6 | 3.17e-7 | 4.38e-6 |

Upstream itself sums energies in float32, so its individual member energies carry up to
~1.4e-5 eV of noise at 68 atoms. Members 1–3 are therefore checked individually against a
looser 5e-5 eV bound; the member 0 and ensemble gates above are the strict ones.

**Geometry optimisation** from randomly distorted starts, against structures relaxed with
PyTorch (`maxForceTol: 1e-3`; gates `|ΔE| < 1e-4` eV, heavy-atom Kabsch RMSD < 0.01 Å,
fmax < 0.01 eV/Å, non-increasing energy):

| molecule | engine / method | steps | \|E − E_torch\| (eV) | RMSD (Å) |
| --- | --- | --- | --- | --- |
| CFClBrI (5 atoms) | WebGPU L-BFGS | 13 | 7.8e-7 | 2.3e-5 |
| acetate (7) | WebGPU L-BFGS | 38 | 5.4e-6 | 2.0e-5 |
| aspirin (21) | WebGPU L-BFGS | 207 | 4.1e-6 | 1.3e-3 |
| CFClBrI | CPU FIRE | 79 | 8.2e-7 | 1.0e-4 |
| acetate | CPU FIRE | 226 | 3.0e-5 | 1.8e-4 |

CPU L-BFGS takes the same number of steps as WebGPU L-BFGS and lands within 3e-6 eV.

## Benchmark

Wall time of one energy + forces evaluation (one optimiser step), median of 30 evaluations
after 5 warm-up, headless Chromium 153 on an NVIDIA GB10 (DGX Spark), Vulkan backend:

| molecule | member 0 | 4-member ensemble |
| --- | --- | --- |
| aspirin (21 atoms) | 3.2 ms | 6.6 ms |
| imatinib (68 atoms) | 3.3 ms | 11.1 ms |

Run-to-run variation is about ±0.5 ms; Chromium's timer resolution is 0.1 ms. The full
aspirin relaxation above (215 evaluations) takes about 0.7 s. GPU memory: 33.7 MiB for the
four members' weights plus about 5 MiB of work buffers at 68 atoms.

## Provenance and licence

- Model and reference code: [isayevlab/aimnetcentral](https://github.com/isayevlab/aimnetcentral),
  audited at `048d4008d802c57123491f9f24440e6e9d90a27f` (MIT).
- Weights: [isayevlab/aimnet2-wb97m-d3](https://huggingface.co/isayevlab/aimnet2-wb97m-d3) at
  revision `9f251a1400101048e2a71f4d28e3c5116bde18eb` (MIT). `scripts/export_aimnet2.py` copies
  the values unchanged (2,205,594 elements per member) and re-reads the shards to confirm
  they are bit-identical. `weights/` is git-ignored.
- This code is MIT licensed (`LICENSE`); upstream credits and citations are in `NOTICE`.

Please cite: D. Anstine, R. Zubatyuk, O. Isayev, *AIMNet2: A Neural Network Potential to Meet
your Neutral, Charged, Organic, and Elemental-Organic Needs*, Chem. Sci. (2025),
[doi:10.1039/D4SC08572H](https://doi.org/10.1039/D4SC08572H).
