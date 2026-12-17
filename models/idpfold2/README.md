# idpfold2-webgpu

A standalone, zero-dependency, pure-ESM WebGPU port of
[IDPFold2](https://github.com/Junjie-Zhu/IDPFold2): ESM-2 650M embeddings feeding a
flow-matching sampler that generates Cα ensembles for disordered proteins, in the browser.

**Status: milestone 2A.** The weight exporter, its verifier and the PyTorch oracle fixtures
are in place. The JavaScript runtime (`src/`) and the browser harness are not written yet.

## Layout

| Path | What |
|---|---|
| `scripts/export_idpfold2.py` | Checkpoints → ≤ 25 MiB shards + `manifest.json`, with 100% tensor accounting |
| `scripts/verify_export.py` | Shard hashes, byte ranges, accounting; strict reload into the upstream module |
| `scripts/dump_fixtures.py` | FP32 and fake-quant goldens through upstream `generating_predict` |
| `scripts/check-no-node-builtins.mjs` | Fails if `src/` touches a Node built-in or global |
| `weights/` | Export output, git-ignored |
| `test/fixtures/` | Goldens; only `index.meta.json` and the upstream PDB texts are tracked |

`scripts/` and `test/` are dev-only and may use Python and Node built-ins. `src/` may not.

## Usage

The Python scripts need PyTorch, `fair-esm`, `omegaconf`, `pandas`, a checkout of upstream
IDPFold2 at commit `be66d6e` and both source checkpoints. Paths default to the ones in
`scripts/_common.py`; the checkpoints can be overridden on the command line.

```sh
python scripts/export_idpfold2.py --model all --precision int8   # weights/idpfold2-int8, weights/esm2-650m-int8
python scripts/verify_export.py --precision int8
python scripts/dump_fixtures.py --precision int8                 # ~12 min on CPU; --cases to pick

npm test                 # pure-ESM check + node tests (weight tests skip if nothing is exported)
npm run check:pure-esm
npm run test:browser     # not implemented yet
```

Both checkpoints are loaded with `weights_only=True`. ESM-2 needs `argparse.Namespace`
allowlisted; `--allow-unsafe-esm-checkpoint` is a last-resort fallback for that file only.

## Weight sets

| Set | Shards | Size | Largest shard |
|---|---|---|---|
| `idpfold2-int8` | 21 | 317.9 MiB | 16.3 MiB |
| `esm2-650m-int8` | 33 | 622.5 MiB | 19.0 MiB |

- **INT8** (default): every large 2-D weight is per-row symmetric int8 with one FP32 scale
  per output row (`scale = max|row| / 127`). Norms, biases, the MoE router, the pair lookup
  matrix, `to_bias`, registers, the 3-D embed / decoder and the ESM token embedding stay FP32.
- **FP16**: the same tensors as IEEE half. **FP32**: reference and debugging only.
- Quantized rows are padded to a multiple of 4 columns (`init_repr_factory.linear_out`
  405 → 408, recorded as `cols_padded`). Offsets are 4-byte aligned; no tensor spans shards.
- IDPFold2: one global shard, then two per layer (MoE up-projections + attention; MoE
  down-projections + conditioning + small tensors). ESM-2: one shard per layer.
- `manifest.json` (`idpfold2-webgpu/weights/1`) lists every tensor with dtype, shape, shard,
  offset, the SHA-256 of its source tensor and a per-shard SHA-256. IDPFold2 exports all
  794 tensors. ESM-2 exports 531 of 570, ships the 33 identical RoPE buffers once and
  excludes the 6 `lm_head` tensors.

## Fixtures

`abeta40` (L=40), `homodimer` (Aβ40:Aβ40, L=80) and `4mvl` (upstream's multimer example,
L=228), each as FP32 ground truth and as fake-quant rebuilt from the shards, seed 42, CPU.
Each `.bin` holds ESM-2 intermediates, static features, `x0`, per-layer tensors and router
choices at steps 0, 100 and 199, and the full 200-step trajectory; the `.json` next to it
is the array index. See `MODEL_CARD.md` for the measured INT8 deltas.

## Upstream behaviour the port must reproduce

- Residue indices are 0-based and restart per chain; chain ids are 1-based.
- The released ESM-2 RoPE frequencies are float16-rounded (0.75, not 0.74989…).
- `xt_dot` divides by `1 − t` with no clamp; the last step runs at `t ≈ 0.99976`.
- MoE routing at sampling time drops no tokens.
- Only `guidance_weight = 1.0` works upstream; residue `X` is not supported.
- Multimer PDB chain letters start at `b`, and residue numbers run across chains.

## License

MIT for this port (`LICENSE`). Upstream licenses and attributions are in `NOTICE`; several
are still marked *to verify* and must be resolved before any weights are published.
