#!/usr/bin/env python
"""Dump PyTorch oracle fixtures for the WebGPU port.

    python scripts/dump_fixtures.py --precision int8

Each case is run twice through the unmodified upstream code: once with the
original FP32 checkpoints (ground truth) and once with weights rebuilt from the
exported shards (fake-quant, i.e. the numbers the browser has to reproduce).
Sampling goes through upstream `generating_predict`; intermediates are read
with forward hooks and a recording subclass of the flow matcher.

Output per case and precision, in test/fixtures/:
    <case>.<precision>.bin / .json    little-endian arrays plus their index
    <case>.<precision>.upstream.pdb   text written by the upstream PDB writer
and one small index.meta.json with hashes, structure statistics and the
FP32-vs-quantized comparison.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from _common import (
    ESM2_CKPT, IDPFOLD2_CKPT, PRECISIONS, REPO_ROOT, UPSTREAM_COMMIT, UPSTREAM_REPO, WeightSet,
    build_esm2, build_idpfold2, esm2_module_state_dict, import_upstream, load_esm2_checkpoint,
    load_esm2_weights, load_idpfold2_state_dict, load_upstream_config, log, rel_rms, set_dir,
    sha256_bytes, sha256_file,
)

ABETA40 = "DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVV"
RECORD_STEPS = (0, 100, 199)
ESM_REPR_LAYERS = (0, 1, 17, 33)
FULL_PAIR_MAX_LEN = 40   # dump the whole pair representation and attention bias up to this length
N_PAIR_SAMPLES = 64
NM_TO_ANGSTROM = 10.0


def load_cases() -> dict[str, dict]:
    """name -> {chains, chain_names, multimer}. 4mvl is read from upstream's own example CSV."""
    import pandas as pd

    row = pd.read_csv(UPSTREAM_REPO / "data" / "multimer_example.csv").set_index("test_case").loc["4mvl"]
    chains_4mvl = row["sequence"].split(":")
    assert chains_4mvl[1] == ABETA40
    return {
        "abeta40": {"chains": [ABETA40], "chain_names": ["abeta40"], "multimer": False},
        "homodimer": {"chains": [ABETA40, ABETA40], "chain_names": ["homodimer_1", "homodimer_2"],
                      "multimer": True},
        "4mvl": {"chains": chains_4mvl, "multimer": True,
                 "chain_names": [f"4mvl_{c}" for c in row["chain_ids"].split(":")]},
    }


# --------------------------------------------------------------------------
# Fixture container
# --------------------------------------------------------------------------

class Fixture:
    """Named arrays, written as one .bin (4-byte aligned) plus a .json index."""

    DTYPES = (np.float32, np.int32, np.uint8)

    def __init__(self):
        self.arrays: dict[str, np.ndarray] = {}

    def put(self, name: str, value, dtype=np.float32) -> None:
        assert name not in self.arrays, f"duplicate fixture array: {name}"
        assert dtype in self.DTYPES
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        self.arrays[name] = np.ascontiguousarray(value).astype(dtype)

    def __getitem__(self, name: str) -> torch.Tensor:
        return torch.from_numpy(self.arrays[name])

    def write(self, stem: Path, meta: dict) -> dict:
        buf, index = bytearray(), []
        for name, array in self.arrays.items():
            buf.extend(b"\0" * (-len(buf) % 4))
            index.append({"name": name, "dtype": array.dtype.name, "shape": list(array.shape),
                          "offset": len(buf), "bytes": array.nbytes})
            buf.extend(array.tobytes())
        # `stem` contains a dot (abeta40.int8), so the suffix is appended, never replaced.
        bin_path, json_path = Path(f"{stem}.bin"), Path(f"{stem}.json")
        bin_path.write_bytes(buf)
        record = {"file": bin_path.name, "bytes": len(buf), "sha256": sha256_bytes(buf)}
        json_path.write_text(json.dumps({**meta, "bin": record, "arrays": index}, indent=1) + "\n")
        return record


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

def load_models(precision: str, args) -> tuple:
    """(esm2, alphabet, idpfold2, weights info). 'fp32' means the original checkpoints."""
    esm_model, alphabet = build_esm2()
    idp_model = build_idpfold2()
    if precision == "fp32":
        ckpt = load_esm2_checkpoint(args.esm2_ckpt, allow_unsafe=args.allow_unsafe_esm_checkpoint)
        load_esm2_weights(esm_model, esm2_module_state_dict(ckpt["model"]))
        idp_model.load_state_dict(load_idpfold2_state_dict(args.idpfold2_ckpt), strict=True)
        info = {"weights": "original checkpoints (FP32 ground truth)"}
    else:
        esm_set = WeightSet(set_dir(args.weights_dir, "esm2", precision))
        idp_set = WeightSet(set_dir(args.weights_dir, "idpfold2", precision))
        load_esm2_weights(esm_model, esm_set.esm2_module_state_dict())
        idp_model.load_state_dict(idp_set.source_state_dict(), strict=True)
        info = {"weights": f"rebuilt from exported {precision} shards (fake-quant)",
                "manifest_sha256": {"esm2": sha256_file(esm_set.manifest_path),
                                    "idpfold2": sha256_file(idp_set.manifest_path)}}
    return esm_model.to(args.device).eval(), alphabet, idp_model.to(args.device).eval(), info


# --------------------------------------------------------------------------
# ESM-2 embedding, as in upstream GenerationDataset.get_esm_embedding
# --------------------------------------------------------------------------

def embed_chain(esm_model, alphabet, name: str, seq: str, fx: Fixture, prefix: str, device) -> torch.Tensor:
    """Embed one chain (batch size 1, like upstream) and record the intermediates."""
    _, _, tokens = alphabet.get_batch_converter()([(name, seq)])
    tokens = tokens.to(device)
    length = int((tokens != alphabet.padding_idx).sum(1)[0])
    assert length == len(seq) + 2

    pre_ln = {}
    handle = esm_model.layers[-1].register_forward_hook(
        lambda _m, _a, out: pre_ln.update(x=out[0]))  # [T, B, E], before emb_layer_norm_after
    try:
        reps = esm_model(tokens, repr_layers=list(ESM_REPR_LAYERS), return_contacts=True)["representations"]
    finally:
        handle.remove()

    fx.put(f"{prefix}.tokens", tokens[0], np.int32)                 # [L+2], BOS ... EOS
    fx.put(f"{prefix}.embed", reps[0][0])                           # after embed * 0.88
    fx.put(f"{prefix}.h1", reps[1][0])
    fx.put(f"{prefix}.h17", reps[17][0])
    fx.put(f"{prefix}.h33_pre_ln", pre_ln["x"][:, 0])
    fx.put(f"{prefix}.h33", reps[33][0])                            # after the final LayerNorm
    plm_emb = reps[33][0, 1: length - 1].cpu()                      # upstream slice: drop BOS / EOS
    fx.put(f"{prefix}.plm_emb", plm_emb)
    return plm_emb


def build_batch(case: dict, plm_embs: list[torch.Tensor], dt: float, name: str, device) -> dict:
    """One collated item of upstream GenerationDataset (batch_size=1, nsamples=1)."""
    from src.common.residue_constants import restypes

    residue_type = torch.cat([torch.tensor([restypes.index(r) for r in seq], dtype=torch.long)
                              for seq in case["chains"]])
    plm_emb = torch.cat(plm_embs, dim=0)
    assert plm_emb.shape[0] == len(residue_type)
    item = {"dt": dt, "nsamples": 1, "nres": plm_emb.shape[0], "plm_emb": plm_emb, "name": name,
            "residue_type": residue_type}
    if case["multimer"]:
        item["residue_idx"] = torch.cat([torch.arange(len(e), dtype=torch.long) for e in plm_embs])
        item["chains"] = torch.cat([torch.ones(len(e), dtype=torch.long) + i
                                    for i, e in enumerate(plm_embs)])
    batch = default_collate([item])
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


# --------------------------------------------------------------------------
# Recording: flow matcher subclass + forward hooks (upstream files untouched)
# --------------------------------------------------------------------------

class Trace:
    """Shared step counter and sink for everything recorded during one sampling run."""

    def __init__(self, fx: Fixture):
        self.fx, self.step = fx, 0
        self.trajectory: list[torch.Tensor] = []
        self.layer_rms: dict[int, list[float]] = {}

    @property
    def active(self) -> bool:
        return self.step in RECORD_STEPS

    def put(self, name: str, value, dtype=np.float32) -> None:
        self.fx.put(f"step{self.step:03d}.{name}", value, dtype)


def make_flow_matcher(trace: Trace):
    from src.model.flow_matching.r3flow import R3NFlowMatcher

    class RecordingFlowMatcher(R3NFlowMatcher):
        def get_schedule(self, *a, **kw):
            ts = super().get_schedule(*a, **kw)
            trace.fx.put("ts", ts)
            return ts

        def sample_reference(self, *a, **kw):
            x0 = super().sample_reference(*a, **kw)
            trace.fx.put("x0", x0[0])
            trace.trajectory.append(x0[0].cpu())
            return x0

        def xt_dot(self, x_1, x_t, t, mask=None):
            v = super().xt_dot(x_1, x_t, t, mask)
            if trace.active:
                trace.put("x1_pred", x_1[0])
                trace.put("v", v[0])
            return v

        def simulation_step(self, **kw):
            x_next, t_next = super().simulation_step(**kw)
            if trace.active:
                trace.put("dt", torch.as_tensor(kw["dt"]).reshape(1))
                trace.put("x_next", x_next[0])
            trace.trajectory.append(x_next[0].cpu())
            trace.step += 1
            return x_next, t_next

    return RecordingFlowMatcher(zero_com=True, scale_ref=1.0)


def sample_pairs(n: int, chain: np.ndarray) -> np.ndarray:
    """Deterministic (i, j) probes: corners, chain boundaries, then a seeded random fill."""
    pairs = [(0, 0), (0, 1), (1, 0), (0, n - 1), (n - 1, 0), (n - 1, n - 1), (n // 2, n // 2 + 1)]
    for b in np.flatnonzero(chain[1:] != chain[:-1]):
        pairs += [(b, b + 1), (b + 1, b), (b, b), (b + 1, b + 1), (0, b + 1), (b + 1, 0)]
    rng = np.random.RandomState(0)
    seen = set()
    pairs = [p for p in pairs if not (p in seen or seen.add(p))]
    while len(pairs) < N_PAIR_SAMPLES:
        p = (int(rng.randint(n)), int(rng.randint(n)))
        if p not in seen:
            seen.add(p)
            pairs.append(p)
    return np.array(pairs, dtype=np.int32)


class ModelProbe:
    """Forward hooks on the upstream IDPFold2 module. Batch index 0 is recorded."""

    def __init__(self, model: torch.nn.Module, trace: Trace):
        self.model, self.trace, self.pairs = model, trace, None
        seq, pair = model.init_repr_factory, model.pair_repr_builder
        creators = [type(c).__name__ for c in list(seq.feat_creators) + list(pair.init_repr_factory.feat_creators)]
        assert creators == ["PLMSeqFeat", "ResidueTypeSeqFeat", "IdxEmbeddingSeqFeat",
                            "ChainBreakPerResidueSeqFeat", "XtPairwiseDistancesPairFeat",
                            "RelativePositionPairFeat"], creators

        static, stepwise = self._static, self._stepwise
        self.handles = [
            model.register_forward_pre_hook(self._on_inputs, with_kwargs=True),
            model.register_forward_hook(stepwise(lambda out: {"coors_pred": out["coors_pred"][0]})),
            seq.register_forward_hook(static(lambda out: {"s_init": out[0]})),
            seq.feat_creators[2].register_forward_hook(static(lambda out: {"iemb": out[0]})),
            seq.feat_creators[3].register_forward_hook(static(lambda out: {"brk": out[0, :, 0]})),
            pair.init_repr_factory.feat_creators[1].register_forward_hook(self._on_rel_pos),
            pair.init_repr_factory.feat_creators[0].register_forward_hook(self._on_dist_bins),
            pair.register_forward_hook(self._on_pair),
            model.cond_factory.feat_creators[0].register_forward_hook(
                stepwise(lambda out: {"temb": out[0, 0]})),
            model.transition_c_2.register_forward_hook(stepwise(lambda out: {"c": out[0, 0]})),
        ]
        for i, layer in enumerate(model.transformer_layers):
            self.handles += [
                layer.transition.register_forward_hook(self._on_transition(i)),
                layer.transition.router_linear.register_forward_hook(self._on_router(i, layer.transition)),
                layer.register_forward_hook(self._on_layer(i)),
                layer.mhba.mha.to_bias.register_forward_hook(self._on_bias(i)),
            ]

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()

    # -- hook factories ------------------------------------------------------
    def _static(self, pick):
        def hook(_module, _args, out):
            if self.trace.step == 0:
                for name, value in pick(out).items():
                    self.trace.fx.put(name, value)
        return hook

    def _stepwise(self, pick):
        def hook(_module, _args, out):
            if self.trace.active:
                for name, value in pick(out).items():
                    self.trace.put(name, value)
        return hook

    # -- hooks -----------------------------------------------------------------
    def _on_inputs(self, _module, args, _kwargs):
        batch, trace = args[0], self.trace
        if trace.step == 0:  # exactly what upstream feeds the network
            trace.fx.put("ridx", batch["residue_pdb_idx"][0], np.int32)
            trace.fx.put("chain", batch["chains"][0], np.int32)
            trace.fx.put("residue_type", batch["residue_type"][0], np.int32)
            trace.fx.put("plm_emb", batch["plm_emb"][0])
            self.pairs = sample_pairs(batch["x_t"].shape[1], trace.fx.arrays["chain"])
            trace.fx.put("pair_sample_ij", self.pairs, np.int32)
        if trace.active:
            assert bool(batch["mask"].all())
            trace.put("x_t", batch["x_t"][0])
            trace.put("t", batch["t"][:1])

    def _on_rel_pos(self, _module, _args, out):
        if self.trace.step == 0:  # 66 relative-position classes, then the 2-way same-chain one-hot
            self.trace.fx.put("rel_pos_code", out[0, ..., :66].argmax(-1), np.uint8)
            self.trace.fx.put("same_chain", out[0, ..., 66:].argmax(-1), np.uint8)

    def _on_dist_bins(self, _module, _args, out):
        if self.trace.active:
            assert bool((out[0].sum(-1) == 1).all())
            self.trace.put("dist_bin", out[0].argmax(-1), np.uint8)

    def _on_pair(self, _module, _args, out):
        if not self.trace.active:
            return
        self.trace.put("pair_sample", out[0][self.pairs[:, 0], self.pairs[:, 1]])
        if out.shape[1] <= FULL_PAIR_MAX_LEN:
            self.trace.put("pair", out[0])

    def _on_bias(self, i: int):
        def hook(_module, _args, out):  # [b, r+n, r+n, heads], registers included
            if self.trace.active and out.shape[1] - self.model.num_registers <= FULL_PAIR_MAX_LEN:
                self.trace.put(f"layer{i}.attn_bias", out[0])
        return hook

    def _on_transition(self, i: int):
        def hook(_module, args, _out):  # the MoE input is x after attention + residual
            if self.trace.active:
                self.trace.put(f"layer{i}.x_attn", args[0][0])
        return hook

    def _on_router(self, i: int, moe):
        def hook(_module, _args, scores):  # softmax probabilities, [b * (r+n), n_experts]
            if not self.trace.active:
                return
            assert scores.shape[0] == self.model.num_registers + len(self.trace.fx.arrays["ridx"])
            weights, indices = moe._top_k(scores)  # same call and normalization as MoE.router
            weights = weights / weights.sum(dim=-1, keepdim=True)
            self.trace.put(f"layer{i}.router_probs", scores)
            self.trace.put(f"layer{i}.router_top2", indices, np.uint8)
            self.trace.put(f"layer{i}.router_weights", weights)
        return hook

    def _on_layer(self, i: int):
        def hook(_module, _args, out):  # [b, r+n, token_dim]
            if self.trace.active:
                self.trace.put(f"layer{i}.x_out", out[0])
                self.trace.layer_rms.setdefault(self.trace.step, []).append(
                    out[0].double().pow(2).mean().sqrt().item())
        return hook


# --------------------------------------------------------------------------
# One case
# --------------------------------------------------------------------------

def structure_stats(x_nm: torch.Tensor, chain: torch.Tensor) -> dict:
    """Radius of gyration and consecutive Ca-Ca distances (within chains), in Angstrom."""
    x = x_nm.double() * NM_TO_ANGSTROM
    rg = (x - x.mean(0)).pow(2).sum(-1).mean().sqrt().item()
    bonds = (x[1:] - x[:-1]).norm(dim=-1)[chain[1:] == chain[:-1]]
    return {"rg_angstrom": rg, "ca_ca_mean": bonds.mean().item(), "ca_ca_std": bonds.std().item(),
            "ca_ca_min": bonds.min().item(), "ca_ca_max": bonds.max().item(), "n_bonds": len(bonds)}


def run_case(name: str, case: dict, precision: str, models: tuple, cfg: dict, args) -> tuple[Fixture, dict]:
    from src.model.integral import generating_predict
    from src.utils.pdb_utils import to_pdb, to_pdb_simple

    esm_model, alphabet, idp_model, weights_info = models
    fx = Fixture()
    started = time.time()

    plm_embs = [embed_chain(esm_model, alphabet, chain_name, seq, fx, f"esm.chain{i}", args.device)
                for i, (chain_name, seq) in enumerate(zip(case["chain_names"], case["chains"]))]
    batch = build_batch(case, plm_embs, cfg["dt"], name, args.device)

    trace = Trace(fx)
    probe = ModelProbe(idp_model, trace)
    torch.manual_seed(args.seed)  # the only random draw in vf mode is x0
    try:
        pred = generating_predict(
            batch=batch, flow_matching=make_flow_matcher(trace), model=idp_model,
            target_pred=cfg["target_pred"], guidance_weight=cfg["guidance_weight"],
            autoguidance_ratio=cfg["autoguidance_ratio"], schedule_args=cfg["schedule"],
            sampling_args=cfg["sampling"], motif_conditioning=cfg["motif_conditioning"],
            self_conditioning=cfg["self_conditioning"], device=args.device,
        ).detach().cpu()
    finally:
        probe.remove()

    nsteps = len(fx.arrays["ts"]) - 1
    assert nsteps == math.ceil(1.0 / cfg["dt"]) == trace.step == len(trace.trajectory) - 1
    assert torch.equal(pred[0], trace.trajectory[-1])
    fx.put("trajectory", torch.stack(trace.trajectory))  # [nsteps + 1, L, 3], nm; row 0 is x0
    fx.put("final_nm", pred[0])
    fx.put("final_angstrom", pred[0] * NM_TO_ANGSTROM)

    # PDB text through the upstream writers, called exactly as inference.py calls them.
    accession = f"{name}.{precision}.upstream"
    if "chains" not in batch:
        to_pdb_simple(atom_positions=pred * 10, residue_ids=batch["residue_type"].squeeze().cpu(),
                      output_dir=str(args.out_dir), accession_code=accession)
    else:
        to_pdb(atom_positions=pred * 10, residue_ids=batch["residue_type"].squeeze().cpu(),
               chain_ids=batch["chains"].squeeze().cpu(), output_dir=str(args.out_dir),
               accession_code=accession)
    pdb_path = args.out_dir / f"{accession}.pdb"

    stats = structure_stats(pred[0], fx["chain"])
    meta = {
        "case": name, "precision": precision, **weights_info,
        "chains": case["chains"], "chain_names": case["chain_names"], "multimer": case["multimer"],
        "length": int(pred.shape[1]), "seed": args.seed, "device": str(args.device),
        "torch": torch.__version__, "upstream_commit": UPSTREAM_COMMIT,
        "nsteps": nsteps, "record_steps": list(RECORD_STEPS), "num_registers": idp_model.num_registers,
        "sampling": cfg["sampling"], "schedule": cfg["schedule"], "target_pred": cfg["target_pred"],
        "units": {"coordinates": "nm unless the name ends in _angstrom", "pdb": "angstrom"},
        "layer_x_out_rms": {f"step{s:03d}": rms for s, rms in trace.layer_rms.items()},
        "stats": stats,
        "pdb": {"file": pdb_path.name, "sha256": sha256_file(pdb_path)},
    }
    record = fx.write(args.out_dir / f"{name}.{precision}", meta)
    log(f"[{name}/{precision}] L={meta['length']} steps={nsteps} Rg={stats['rg_angstrom']:.3f} A "
        f"CA-CA={stats['ca_ca_mean']:.4f}+-{stats['ca_ca_std']:.4f} A "
        f"{len(fx.arrays)} arrays {record['bytes'] / 2**20:.1f} MiB in {time.time() - started:.0f}s")
    summary = {"bin": record, "pdb": meta["pdb"], "length": meta["length"], "stats": stats}
    return fx, summary


# --------------------------------------------------------------------------
# FP32 vs quantized
# --------------------------------------------------------------------------

def forced_single_steps(ref: Fixture, idp_model, device) -> dict:
    """Quantized IDPFold2 on the FP32 run's exact inputs: isolates its own quantization error."""
    out = {}
    for step in RECORD_STEPS:
        key = f"step{step:03d}"
        nn_in = {"x_t": ref[f"{key}.x_t"][None], "t": ref[f"{key}.t"],
                 "mask": torch.ones(1, len(ref.arrays["ridx"]), dtype=torch.bool),
                 "plm_emb": ref["plm_emb"][None], "residue_type": ref["residue_type"][None].long(),
                 "residue_pdb_idx": ref["ridx"][None].long(), "chains": ref["chain"][None].long()}
        nn_in = {k: v.to(device) for k, v in nn_in.items()}
        pred = idp_model(nn_in, force_moe_capacity=False)["coors_pred"][0].cpu()
        out[key] = rel_rms(pred, ref[f"{key}.coors_pred"])
    return out


def compare(ref: Fixture, quant: Fixture, n_chains: int, forced: dict) -> dict:
    esm = []
    for i in range(n_chains):
        a, b = quant[f"esm.chain{i}.plm_emb"].double(), ref[f"esm.chain{i}.plm_emb"].double()
        cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
        esm.append({"rel_rms": rel_rms(a, b), "cosine_mean": cos.mean().item(), "cosine_min": cos.min().item()})

    top2 = []
    for step in RECORD_STEPS:
        same = [(ref[f"step{step:03d}.layer{i}.router_top2"].sort(-1).values
                 == quant[f"step{step:03d}.layer{i}.router_top2"].sort(-1).values).all(-1).float().mean().item()
                for i in range(10)]
        top2.append(min(same))

    delta = (quant["final_angstrom"] - ref["final_angstrom"]).double()
    assert torch.equal(ref["x0"], quant["x0"]), "the two runs must start from the same x0"
    return {
        "esm_plm_emb": esm,
        "forced_single_step_rel_rms": forced,
        "end_to_end_coors_pred_rel_rms": {f"step{s:03d}": rel_rms(quant[f"step{s:03d}.coors_pred"],
                                                                 ref[f"step{s:03d}.coors_pred"])
                                          for s in RECORD_STEPS},
        "end_to_end_min_layer_top2_agreement": dict(zip((f"step{s:03d}" for s in RECORD_STEPS), top2)),
        "final_rmsd_angstrom_unaligned": delta.pow(2).sum(-1).mean().sqrt().item(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--precision", choices=PRECISIONS, default="int8",
                    help="exported set to run next to the FP32 ground truth ('fp32' = ground truth only)")
    ap.add_argument("--cases", nargs="+", default=["abeta40", "homodimer", "4mvl"])
    ap.add_argument("--weights-dir", type=Path, default=REPO_ROOT / "weights")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "test" / "fixtures")
    ap.add_argument("--idpfold2-ckpt", type=Path, default=IDPFOLD2_CKPT)
    ap.add_argument("--esm2-ckpt", type=Path, default=ESM2_CKPT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu", help="cpu keeps x0 and the trajectory reproducible")
    ap.add_argument("--allow-unsafe-esm-checkpoint", action="store_true",
                    help="same ESM-2-only fallback as export_idpfold2.py")
    args = ap.parse_args()

    import_upstream()
    cases = load_cases()
    unknown = sorted(set(args.cases) - set(cases))
    assert not unknown, f"unknown cases {unknown}; choose from {sorted(cases)}"
    cfg = load_upstream_config()
    assert cfg["guidance_weight"] == 1.0 and cfg["sampling"]["sampling_mode"] == "vf"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    precisions = ["fp32"] + ([args.precision] if args.precision != "fp32" else [])

    index = {"seed": args.seed, "device": str(args.device), "torch": torch.__version__,
             "upstream_commit": UPSTREAM_COMMIT, "record_steps": list(RECORD_STEPS), "cases": {}}
    index_path = args.out_dir / "index.meta.json"
    if index_path.is_file():  # keep cases from earlier runs made with the same settings
        previous = json.loads(index_path.read_text())
        if {k: v for k, v in previous.items() if k != "cases"} == {k: v for k, v in index.items() if k != "cases"}:
            index["cases"] = previous["cases"]
    fixtures: dict[tuple[str, str], Fixture] = {}
    with torch.inference_mode():
        for precision in precisions:
            models = load_models(precision, args)
            for name in args.cases:
                fx, summary = run_case(name, cases[name], precision, models, cfg, args)
                fixtures[name, precision] = fx
                if precision == "fp32":
                    index["cases"][name] = {}  # a fresh ground truth invalidates older comparisons
                index["cases"][name][precision] = summary
                if precision != "fp32":
                    ref = fixtures[name, "fp32"]
                    forced = forced_single_steps(ref, models[2], args.device)
                    result = compare(ref, fx, len(cases[name]["chains"]), forced)
                    index["cases"][name][f"{precision}_vs_fp32"] = result
                    log(f"[{name}] {precision} vs fp32: ESM relRMS "
                        f"{max(e['rel_rms'] for e in result['esm_plm_emb']):.4f} cos>="
                        f"{min(e['cosine_min'] for e in result['esm_plm_emb']):.5f} | forced step relRMS "
                        f"{max(forced.values()):.4f} | final RMSD "
                        f"{result['final_rmsd_angstrom_unaligned']:.4f} A")
            del models

    index_path.write_text(json.dumps(index, indent=1) + "\n")
    log(f"wrote {index_path}")


if __name__ == "__main__":
    main()
