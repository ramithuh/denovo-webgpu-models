# Model card: IDPFold2 (WebGPU export)

## What it is

IDPFold2 generates Cα-only conformational ensembles of intrinsically disordered proteins
from sequence. Two networks run in sequence:

| Model | Architecture | Source tensors | Parameters |
|---|---|---|---|
| ESM-2 650M (`esm2_t33_650M_UR50D`) | 33 layers, d=1280, 20 heads, RoPE | 570 | 651,085,889 |
| IDPFold2 (`IDPFold2_ema_0.999_260114.pth`) | 10 layers, d=768, 12 heads, pair-biased attention, 5-expert top-2 MoE + shared expert, 10 registers | 794 | 329,433,088 |

Sampling is R3 flow matching: 200 Euler steps on a log schedule (`p = 2`), plain
vector-field mode, `v` parameterization. Coordinates are in nm; PDB output is in Å.

- Upstream code: <https://github.com/Junjie-Zhu/IDPFold2> at `be66d6ea280e140c87eeac61d6c7d4b33230c310`
- Checkpoint: Zenodo DOI `10.5281/zenodo.18239595`, SHA-256
  `97d158a069336f26c774e2e814d9becdfedbad5c2de33a819881eadfedb856ce`
- Training data named by the upstream README: PDB, mdCATH, IDRome-o, AF-CALVADOS.

These weights are a re-encoding of the upstream checkpoints. Nothing was retrained.

## Precision

| Tensor class | INT8 set | FP16 set |
|---|---|---|
| 2-D weights with ≥ 131,072 elements, except the pair `linear_out` lookup | int8, per-row symmetric, FP32 row scale | float16 |
| Norms, biases, MoE router, `to_bias`, registers, 3-D embed / decoder, ESM token embedding | float32 | float32 |
| Activations and ODE state | float32 | float32 |

Quantizer: `s_r = max_k |W[r,k]| / 127` (1.0 for an all-zero row),
`q = clamp(rint(W / s_r), −127, 127)`.

| | INT8 tensors | INT8 params | Rows (scales) | FP32 tensors | FP32 params |
|---|---|---|---|---|---|
| IDPFold2 | 370 | 328,974,080 | 438,272 | 424 | 459,008 |
| ESM-2 | 198 | 648,806,400 | 380,160 | 333 | 593,920 |

Weight round-trip error is 0.7–1.1% relRMS per tensor class, always within half a
quantization step.

## Measured INT8 vs FP32 (PyTorch, CPU, seed 42, one sample per case)

FP32 = original checkpoints through unmodified upstream code. INT8 = the same code with
weights rebuilt from the exported shards. Raw values are in `test/fixtures/index.meta.json`.

| | `abeta40` (L=40) | `homodimer` (L=80) | `4mvl` (L=228) |
|---|---|---|---|
| ESM-2 embedding relRMS, per chain | 0.0089 | 0.0089, 0.0089 | 0.0254, 0.0089 |
| ESM-2 min per-residue cosine | 0.99993 | 0.99993 | 0.99931 |
| IDPFold2 single step on FP32 inputs, relRMS at steps 0 / 100 / 199 | 0.0018 / 0.0074 / 0.0061 | 0.0018 / 0.0085 / 0.0093 | 0.0033 / 0.0084 / 0.0084 |
| Worst-layer router top-2 agreement along the run | 96–98% | 96–98% | 94–97% |
| Final structure RMSD after 200 steps, no superposition | 0.040 Å | 0.252 Å | 0.126 Å |
| Rg, FP32 → INT8 | 17.172 → 17.170 Å | 12.634 → 12.526 Å | 16.553 → 16.548 Å |
| Mean Cα–Cα, FP32 → INT8 | 3.7984 → 3.7987 Å | 3.8183 → 3.8198 Å | 3.8048 → 3.8038 Å |

Read against the plan's initial gates: the Aβ40 embedding (0.009 ± 0.002, cosine ≥ 0.9999)
and Aβ40 trajectory (≤ 0.10 Å) gates pass. The single-step gate (relRMS ≤ 0.005) passes at
step 0 and **fails at steps 100 and 199 in all three cases**, and the 188-residue chain of
4mvl has an ESM-2 embedding error about three times the Aβ40 figure. Those gates were
written before any measurement and have not been recalibrated; the FP32 keep-list has not
been widened. Treat INT8 as provisional until that is decided.

These are single-sample comparisons from one fixed `x0`. They say how far INT8 moves one
trajectory, not whether ensemble statistics are preserved.

## Upstream behaviours kept as they are

- Residue indices are 0-based and restart per chain; chain ids are 1-based.
- The released ESM-2 RoPE `inv_freq` buffers are float16-rounded values of
  `1 / 10000^(2m/64)`. The export ships the stored values, not the formula.
- ESM-2 token-dropout rescaling multiplies the embedding by 0.88 at inference.
- The conditioning vector depends only on `t`; registers get zero conditioning.
- `xt_dot` divides by `1 − t` without a clamp.
- MoE capacity limits are off during sampling.
- Classifier-free and auto-guidance do not work upstream; only `guidance_weight = 1.0`.
- Residue `X` and other non-canonical letters cannot be run.
- Multimer PDB chain letters start at `b`; residue numbers run across chains.

## Limits

- Cα traces only. No side chains or backbone atoms.
- Not validated here against experimental observables; see the upstream work for that.
- Research use. Not for clinical or diagnostic decisions.

## Licenses

- **Port code (`idpfold2-webgpu`):** MIT License.
- **Upstream IDPFold2 code (`Junjie-Zhu/IDPFold2`):** MIT License.
- **IDPFold2 weights (Zenodo `10.5281/zenodo.18239595`):** Creative Commons Attribution 4.0 International (CC BY 4.0).
- **ESM-2 650M (`facebookresearch/esm`):** MIT License.
- **Citation:** Zhu, J., von Bülow, S., Liu, H., Lindorff-Larsen, K. & Chen, H.-F. Conformational ensemble prediction for multidomain proteins and complexes. *Nature* (2026). https://doi.org/10.1038/s41586-026-11440-4
