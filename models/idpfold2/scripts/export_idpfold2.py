#!/usr/bin/env python
"""Export IDPFold2 and ESM-2 650M weights to <= 25 MiB shards plus a manifest.

    python scripts/export_idpfold2.py --model all --precision int8

Every source tensor gets exactly one disposition (exported, derived or
excluded) and the script refuses to write anything if one is unaccounted for.
Layout and arithmetic follow sections 2, 3 and 6.1 of the port plan.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch

from _common import (
    ESM2_CKPT, ESM2_DIM, ESM2_FFN, ESM2_HEADS, ESM2_LAYERS, ESM2_PREFIX, IDPFOLD2_CKPT,
    IDPFOLD2_CKPT_SHA256, IDPFOLD2_DOI, MANIFEST_FORMAT, PRECISIONS, REPO_ROOT, SET_NAMES,
    UPSTREAM_COMMIT, UPSTREAM_REPO, build_esm2, build_idpfold2, esm2_inv_freq, import_upstream,
    load_esm2_checkpoint, load_idpfold2_state_dict, load_upstream_config, log, quantize_rows_int8,
    set_dir, sha256_bytes, sha256_file, tensor_bytes,
)

QUANT, KEEP = "quant", "keep"  # per-row quantized 2-D weight / always FP32
QUANT_DTYPE = {"int8": "int8", "fp16": "float16", "fp32": "float32"}

IDPFOLD2_TENSORS, IDPFOLD2_PARAMS = 794, 329_433_088
ESM2_TENSORS, ESM2_PARAMS = 570, 651_085_889

# Expected (tensors, params) per class; a renamed or reshaped tensor cannot
# slip through on the totals alone.
IDPFOLD2_CLASSES = {QUANT: (370, 328_974_080), KEEP: (424, 459_008)}
IDPFOLD2_QUANT_ROWS = 438_272
ESM2_CLASSES = {QUANT: (198, 648_806_400), KEEP: (333, 593_920), "derived": (33, 1_056),
                "excluded": (6, 1_684_513)}
ESM2_QUANT_ROWS = 380_160

Spec = dict[str, tuple[tuple[int, ...], str]]  # source key -> (shape, class)


# --------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------

@dataclass
class Blob:
    entry: dict   # manifest record, without shard / offset / bytes
    data: bytes


def encode_source(name: str, w: torch.Tensor, cls: str, precision: str,
                  bundle: str) -> tuple[Blob, Blob | None]:
    """Encode one checkpoint tensor. Returns (weight, row scales or None)."""
    assert w.dtype == torch.float32, f"{name}: {w.dtype}"
    entry = {"name": name, "dtype": "float32", "shape": list(w.shape), "source": "checkpoint",
             "bundle": bundle, "src_sha256": sha256_bytes(tensor_bytes(w))}
    if cls == KEEP:
        return Blob(entry, tensor_bytes(w)), None

    assert w.ndim == 2, f"{name}: quantized class must be 2-D"
    # Columns are padded to a multiple of 4 so a row is a whole number of
    # packed u32 words (4 x int8, 2 x half or vec4<f32> on the input side).
    cols_padded = 4 * math.ceil(w.shape[1] / 4)
    entry["cols_padded"] = cols_padded
    entry["dtype"] = QUANT_DTYPE[precision]
    pad = (0, cols_padded - w.shape[1])

    if precision == "int8":
        q, scale = quantize_rows_int8(w)
        scale_name = f"{name}#scale"
        entry["quant"] = {"scheme": "per_row_symmetric", "scale": scale_name}
        scale_entry = {"name": scale_name, "dtype": "float32", "shape": [w.shape[0]],
                       "source": "quant_scale", "bundle": bundle}
        return (Blob(entry, tensor_bytes(torch.nn.functional.pad(q, pad))),
                Blob(scale_entry, tensor_bytes(scale)))

    stored = torch.nn.functional.pad(w, pad)
    if precision == "fp16":
        stored = stored.to(torch.float16)
        assert torch.isfinite(stored).all(), f"{name}: overflow in float16"
    return Blob(entry, tensor_bytes(stored)), None


def encode_derived(name: str, t: torch.Tensor, bundle: str = "derived") -> Blob:
    assert t.dtype == torch.float32
    entry = {"name": name, "dtype": "float32", "shape": list(t.shape), "source": "derived",
             "bundle": bundle}
    return Blob(entry, tensor_bytes(t))


# --------------------------------------------------------------------------
# Shard packing
# --------------------------------------------------------------------------

class ShardPacker:
    """Greedy packer. A tensor never spans shards; offsets are 4-byte aligned."""

    def __init__(self, out_dir: Path, prefix: str, limit: int):
        self.out_dir, self.prefix, self.limit = out_dir, prefix, limit
        self.shards: list[dict] = []
        self.tensors: list[dict] = []
        self._buf = bytearray()

    def add_group(self, blobs: list[Blob]) -> None:
        """A group starts on a fresh shard and spills into more only if it has to."""
        self._flush()
        for blob in blobs:
            size = len(blob.data)
            if size > self.limit:
                raise ValueError(f"{blob.entry['name']}: {size} B does not fit one "
                                 f"{self.limit} B shard; raise --shard-mib")
            offset = -(-len(self._buf) // 4) * 4
            if offset + size > self.limit:
                self._flush()
                offset = 0
            self._buf.extend(b"\0" * (offset - len(self._buf)))
            self._buf.extend(blob.data)
            self.tensors.append({**blob.entry, "shard": len(self.shards), "offset": offset,
                                 "bytes": size})

    def _flush(self) -> None:
        if not self._buf:
            return
        assert len(self._buf) <= self.limit, "shard over the hard limit"
        name = f"{self.prefix}-{len(self.shards):03d}.bin"
        (self.out_dir / name).write_bytes(self._buf)
        self.shards.append({"file": name, "bytes": len(self._buf), "sha256": sha256_bytes(self._buf)})
        self._buf = bytearray()

    def close(self) -> None:
        self._flush()
        assert all(s["bytes"] <= self.limit for s in self.shards)


# --------------------------------------------------------------------------
# IDPFold2: expected tensors (plan section 2.1) and shard layout (section 6.1)
# --------------------------------------------------------------------------

def _adaln(spec: Spec, prefix: str, dim: int, dim_cond: int = 512) -> None:
    spec[f"{prefix}.norm_cond.weight"] = ((dim_cond,), KEEP)
    spec[f"{prefix}.norm_cond.bias"] = ((dim_cond,), KEEP)
    spec[f"{prefix}.to_gamma.0.weight"] = ((dim, dim_cond), QUANT)
    spec[f"{prefix}.to_gamma.0.bias"] = ((dim,), KEEP)
    spec[f"{prefix}.to_beta.weight"] = ((dim, dim_cond), QUANT)


def _out_scale(spec: Spec, prefix: str) -> None:
    spec[f"{prefix}.to_adaln_zero_gamma.0.weight"] = ((768, 512), QUANT)
    spec[f"{prefix}.to_adaln_zero_gamma.0.bias"] = ((768,), KEEP)


def _expert_prefixes(layer: int) -> list[str]:
    """Routed experts 0..4, then the shared expert (stacked as index 5 at runtime)."""
    base = f"transformer_layers.{layer}.transition"
    return [f"{base}.experts.expert.{e}" for e in range(5)] + [f"{base}.shared_expert"]


def idpfold2_spec() -> Spec:
    spec: Spec = {
        "registers": ((10, 768), KEEP),
        "linear_3d_embed.weight": ((768, 3), KEEP),
        "init_repr_factory.feat_creators.0.linear.weight": ((256, 1280), QUANT),
        "init_repr_factory.feat_creators.0.linear.bias": ((256,), KEEP),
        "init_repr_factory.linear_out.weight": ((768, 405), QUANT),
        "cond_factory.linear_out.weight": ((512, 256), QUANT),
        "transition_c_1.swish_linear.0.weight": ((2048, 512), QUANT),
        "transition_c_1.linear_out.weight": ((512, 1024), QUANT),
        "transition_c_2.swish_linear.0.weight": ((2048, 512), QUANT),
        "transition_c_2.linear_out.weight": ((512, 1024), QUANT),
        # Used as column lookups for the pair table, so it stays FP32.
        "pair_repr_builder.init_repr_factory.linear_out.weight": ((512, 132), KEEP),
        "pair_repr_builder.init_repr_factory.ln_out.weight": ((512,), KEEP),
        "pair_repr_builder.init_repr_factory.ln_out.bias": ((512,), KEEP),
        "pair_repr_builder.cond_factory.linear_out.weight": ((512, 256), QUANT),
        "pair_repr_builder.cond_factory.ln_out.weight": ((512,), KEEP),
        "pair_repr_builder.cond_factory.ln_out.bias": ((512,), KEEP),
        "coors_3d_decoder.0.weight": ((768,), KEEP),
        "coors_3d_decoder.0.bias": ((768,), KEEP),
        "coors_3d_decoder.1.weight": ((3, 768), KEEP),
    }
    _adaln(spec, "pair_repr_builder.adaln", dim=512)
    for layer in range(10):
        mhba = f"transformer_layers.{layer}.mhba"
        _adaln(spec, f"{mhba}.adaln", dim=768)
        spec[f"{mhba}.mha.to_qkv.weight"] = ((2304, 768), QUANT)
        spec[f"{mhba}.mha.to_qkv.bias"] = ((2304,), KEEP)
        spec[f"{mhba}.mha.to_g.weight"] = ((768, 768), QUANT)
        spec[f"{mhba}.mha.to_g.bias"] = ((768,), KEEP)
        spec[f"{mhba}.mha.to_out_node.weight"] = ((768, 768), QUANT)
        spec[f"{mhba}.mha.to_out_node.bias"] = ((768,), KEEP)
        for norm, dim in (("node_norm", 768), ("q_layer_norm", 768), ("k_layer_norm", 768),
                          ("pair_norm", 512)):
            spec[f"{mhba}.mha.{norm}.weight"] = ((dim,), KEEP)
            spec[f"{mhba}.mha.{norm}.bias"] = ((dim,), KEEP)
        spec[f"{mhba}.mha.to_bias.weight"] = ((12, 512), KEEP)
        _out_scale(spec, f"{mhba}.scale_output")
        for expert in _expert_prefixes(layer):
            _adaln(spec, f"{expert}.adaln", dim=768)
            spec[f"{expert}.transition.swish_linear.0.weight"] = ((3072, 768), QUANT)
            spec[f"{expert}.transition.linear_out.weight"] = ((768, 1536), QUANT)
            _out_scale(spec, f"{expert}.scale_output")
        spec[f"transformer_layers.{layer}.transition.router_linear.0.weight"] = ((5, 768), KEEP)
    return spec


def idpfold2_layer_bundles(layer: int) -> dict[str, list[str]]:
    """GPU bundle -> ordered source keys (plan section 5.6)."""
    mhba = f"transformer_layers.{layer}.mhba"
    experts = _expert_prefixes(layer)
    cond = []
    for module in [mhba] + experts:  # attention, expert 0..4, shared: (gamma, beta, z) each
        cond += [f"{module}.adaln.to_gamma.0.weight", f"{module}.adaln.to_beta.weight",
                 f"{module}.scale_output.to_adaln_zero_gamma.0.weight"]
    return {
        "moe.up": [f"{e}.transition.swish_linear.0.weight" for e in experts],
        "attn": [f"{mhba}.mha.to_qkv.weight", f"{mhba}.mha.to_g.weight",
                 f"{mhba}.mha.to_out_node.weight"],
        "moe.down": [f"{e}.transition.linear_out.weight" for e in experts],
        "cond": cond,
    }


def idpfold2_derived() -> list[Blob]:
    """Constant tables evaluated by PyTorch FP32 with the upstream functions themselves."""
    from src.model.flow_matching.r3flow import R3NFlowMatcher
    from src.utils.idx_emb_utils import get_index_embedding, get_time_embedding

    cfg = load_upstream_config()
    model_cfg = cfg["model"]
    nsteps = math.ceil(1.0 / cfg["dt"])
    assert nsteps == 200 and cfg["schedule"] == {"schedule_mode": "log", "schedule_p": 2.0}

    idx_emb = get_index_embedding(torch.arange(1024), edim=model_cfg["idx_emb_dim"])
    ts = R3NFlowMatcher(zero_com=True, scale_ref=1.0).get_schedule(mode="log", nsteps=nsteps, p1=2.0)
    time_emb = get_time_embedding(ts[:-1], edim=model_cfg["t_emb_dim"])
    limits = torch.linspace(model_cfg["xt_pair_dist_min"], model_cfg["xt_pair_dist_max"],
                            model_cfg["xt_pair_dist_dim"] - 1)

    derived = {"derived.idx_emb": (idx_emb, (1024, 128)),
               "derived.ts_log_p2_n200": (ts, (201,)),
               "derived.time_emb_n200": (time_emb, (200, 256)),
               "derived.dist_bin_limits": (limits, (63,))}
    for name, (t, shape) in derived.items():
        assert tuple(t.shape) == shape and t.dtype == torch.float32, (name, t.shape, t.dtype)
    assert ts[0] == 0 and ts[-1] == 1
    return [encode_derived(name, t) for name, (t, _) in derived.items()]


def idpfold2_groups(sd: dict[str, torch.Tensor], spec: Spec, precision: str,
                    assigned: set[str]) -> Iterator[list[Blob]]:
    """One global shard, then per layer A = moe.up + attn and B = moe.down + cond + small."""

    def enc(key: str, bundle: str) -> tuple[Blob, Blob | None]:
        assert key not in assigned, f"double assignment: {key}"
        assigned.add(key)
        return encode_source(key, sd[key], spec[key][1], precision, bundle)

    weights, scales = [], []
    for key in sd:
        if not key.startswith("transformer_layers."):
            w, s = enc(key, "global")
            weights.append(w)
            scales += [s] if s else []
    yield weights + scales + idpfold2_derived()

    for layer in range(10):
        bundles = idpfold2_layer_bundles(layer)
        encoded = {b: [enc(k, f"layer{layer}.{b}") for k in keys] for b, keys in bundles.items()}
        small_bundle = f"layer{layer}.small"
        # Row scales ride in `small`, in bundle order, so each bundle's scales are contiguous.
        small = [s for pairs in encoded.values() for _, s in pairs if s]
        for blob in small:
            blob.entry["bundle"] = small_bundle
        prefix = f"transformer_layers.{layer}."
        small += [enc(k, small_bundle)[0] for k in sd if k.startswith(prefix) and k not in assigned]
        yield [w for b in ("moe.up", "attn") for w, _ in encoded[b]]
        yield [w for b in ("moe.down", "cond") for w, _ in encoded[b]] + small


# --------------------------------------------------------------------------
# ESM-2 650M: expected tensors (plan section 2.2), one shard per layer
# --------------------------------------------------------------------------

ESM2_ATTN_WEIGHTS = ("self_attn.q_proj.weight", "self_attn.k_proj.weight",
                     "self_attn.v_proj.weight", "self_attn.out_proj.weight")
ESM2_EXCLUDE_REASONS = {
    "encoder.lm_head.": "masked-LM logits head; the port only reads representations[33]",
    "encoder.contact_head.": "contact regression head; upstream never reads the contacts output",
}


def esm2_spec() -> Spec:
    d, f = ESM2_DIM, ESM2_FFN
    spec: Spec = {
        f"{ESM2_PREFIX}embed_tokens.weight": ((33, d), KEEP),
        f"{ESM2_PREFIX}emb_layer_norm_after.weight": ((d,), KEEP),
        f"{ESM2_PREFIX}emb_layer_norm_after.bias": ((d,), KEEP),
        "encoder.lm_head.weight": ((33, d), "excluded"),
        "encoder.lm_head.bias": ((33,), "excluded"),
        "encoder.lm_head.dense.weight": ((d, d), "excluded"),
        "encoder.lm_head.dense.bias": ((d,), "excluded"),
        "encoder.lm_head.layer_norm.weight": ((d,), "excluded"),
        "encoder.lm_head.layer_norm.bias": ((d,), "excluded"),
    }
    for layer in range(ESM2_LAYERS):
        p = f"{ESM2_PREFIX}layers.{layer}."
        for name in ESM2_ATTN_WEIGHTS:
            spec[p + name] = ((d, d), QUANT)
            spec[p + name.replace(".weight", ".bias")] = ((d,), KEEP)
        spec[p + "self_attn.rot_emb.inv_freq"] = ((32,), "derived")
        spec[p + "fc1.weight"] = ((f, d), QUANT)
        spec[p + "fc1.bias"] = ((f,), KEEP)
        spec[p + "fc2.weight"] = ((d, f), QUANT)
        spec[p + "fc2.bias"] = ((d,), KEEP)
        for norm in ("self_attn_layer_norm", "final_layer_norm"):
            spec[p + f"{norm}.weight"] = ((d,), KEEP)
            spec[p + f"{norm}.bias"] = ((d,), KEEP)
    return spec


def esm2_groups(sd: dict[str, torch.Tensor], spec: Spec, precision: str,
                assigned: set[str]) -> Iterator[list[Blob]]:
    """Layer l -> group l. The embedding, final LayerNorm and RoPE table lead group 0."""

    def enc(key: str, bundle: str) -> tuple[Blob, Blob | None]:
        assert key not in assigned, f"double assignment: {key}"
        assigned.add(key)
        return encode_source(key, sd[key], spec[key][1], precision, bundle)

    head = [enc(k, "global")[0] for k in sd
            if spec[k][1] == KEEP and not k.startswith(f"{ESM2_PREFIX}layers.")]
    head.append(encode_derived("derived.rot_inv_freq", esm2_inv_freq(), bundle="global"))

    for layer in range(ESM2_LAYERS):
        p = f"{ESM2_PREFIX}layers.{layer}."
        pairs = [enc(p + n, f"layer{layer}.{b}") for b, names in
                 (("attn", ESM2_ATTN_WEIGHTS), ("ffn", ("fc1.weight", "fc2.weight"))) for n in names]
        small_bundle = f"layer{layer}.small"
        small = [s for _, s in pairs if s]
        for blob in small:
            blob.entry["bundle"] = small_bundle
        small += [enc(k, small_bundle)[0] for k in sd
                  if k.startswith(p) and spec[k][1] == KEEP and k not in assigned]
        yield (head if layer == 0 else []) + [w for w, _ in pairs] + small


# --------------------------------------------------------------------------
# Accounting and manifest
# --------------------------------------------------------------------------

def check_against_spec(sd: dict[str, torch.Tensor], spec: Spec, tensors: int, params: int,
                       classes: dict[str, tuple[int, int]]) -> None:
    """Hard asserts on the source checkpoint, before anything is written."""
    missing, unexpected = sorted(set(spec) - set(sd)), sorted(set(sd) - set(spec))
    assert not missing and not unexpected, f"key set mismatch: missing={missing} unexpected={unexpected}"
    for key, (shape, _) in spec.items():
        assert tuple(sd[key].shape) == shape, f"{key}: {tuple(sd[key].shape)} != {shape}"
        assert sd[key].dtype == torch.float32, f"{key}: {sd[key].dtype}"
    total = sum(v.numel() for v in sd.values())
    assert (len(sd), total) == (tensors, params), f"{len(sd)} tensors / {total} params"
    for cls, expected in classes.items():
        keys = [k for k, (_, c) in spec.items() if c == cls]
        got = (len(keys), sum(sd[k].numel() for k in keys))
        assert got == expected, f"class {cls}: {got} != {expected}"


def build_accounting(sd: dict[str, torch.Tensor], spec: Spec, assigned: set[str],
                     source_derived: list[dict], excluded: list[dict],
                     manifest_tensors: list[dict]) -> dict:
    exported = [t for t in manifest_tensors if t["source"] == "checkpoint"]
    accounted = Counter(assigned)
    accounted.update(e["name"] for e in source_derived + excluded)
    doubles = sorted(k for k, n in accounted.items() if n > 1)
    unaccounted = sorted(set(sd) - set(accounted))
    assert not doubles, f"tensors with more than one disposition: {doubles}"
    assert not unaccounted, f"UNACCOUNTED tensors: {unaccounted}"
    assert {t["name"] for t in exported} == assigned
    assert len(exported) + len(source_derived) + len(excluded) == len(sd)

    by_dtype: dict[str, dict] = {}
    for t in manifest_tensors:
        key = t["dtype"] if t["source"] == "checkpoint" else t["source"]
        row = by_dtype.setdefault(key, {"tensors": 0, "bytes": 0})
        row["tensors"] += 1
        row["bytes"] += t["bytes"]
    return {
        "source_tensors": len(sd),
        "source_params": sum(v.numel() for v in sd.values()),
        "exported": len(exported),
        "exported_params": sum(math.prod(t["shape"]) for t in exported),
        "source_derived": source_derived,
        "excluded": excluded,
        "derived_tensors": sum(t["source"] == "derived" for t in manifest_tensors),
        "scale_tensors": sum(t["source"] == "quant_scale" for t in manifest_tensors),
        "unaccounted": len(unaccounted),
        "stored": by_dtype,
    }


def write_set(*, model: str, precision: str, out_root: Path, shard_mib: int, groups, sd, spec,
              assigned: set[str], source: dict, config: dict, source_derived=(), excluded=()) -> Path:
    out_dir = set_dir(out_root, model, precision)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in list(out_dir.glob("*.bin")) + list(out_dir.glob("manifest.json")):
        stale.unlink()

    limit = shard_mib * 1024 * 1024
    packer = ShardPacker(out_dir, f"{SET_NAMES[model]}-{precision}", limit)
    for group in groups:
        packer.add_group(group)
    packer.close()

    accounting = build_accounting(sd, spec, assigned, list(source_derived), list(excluded),
                                  packer.tensors)
    manifest = {
        "format": MANIFEST_FORMAT,
        "model": model,
        "precision": precision,
        "source": source,
        "config": config,
        "shard_limit_bytes": limit,
        "total_bytes": sum(s["bytes"] for s in packer.shards),
        "accounting": accounting,
        "shards": packer.shards,
        "tensors": packer.tensors,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")

    largest = max(s["bytes"] for s in packer.shards)
    assert largest <= limit, f"shard of {largest} B exceeds the {limit} B limit"
    log(f"[{model}] {accounting['source_tensors']} source tensors = {accounting['exported']} exported "
        f"+ {len(accounting['source_derived'])} derived + {len(accounting['excluded'])} excluded; "
        f"{accounting['unaccounted']} unaccounted")
    for cls, row in accounting["stored"].items():
        log(f"[{model}]   {cls:<12} {row['tensors']:>4} tensors {row['bytes']:>12,} B")
    log(f"[{model}] wrote {len(packer.shards)} shards, {manifest['total_bytes']:,} B "
        f"({manifest['total_bytes'] / 2**20:.2f} MiB), largest {largest:,} B "
        f"<= {limit:,} B -> {out_dir}")
    return out_dir


# --------------------------------------------------------------------------
# Per-model drivers
# --------------------------------------------------------------------------

def export_idpfold2(args) -> Path:
    digest = sha256_file(args.idpfold2_ckpt)
    assert digest == IDPFOLD2_CKPT_SHA256, f"unexpected IDPFold2 checkpoint SHA-256: {digest}"
    import_upstream()
    sd = load_idpfold2_state_dict(args.idpfold2_ckpt)  # weights_only=True, always
    log(f"[idpfold2] loaded {args.idpfold2_ckpt.name} with weights_only=True")

    spec = idpfold2_spec()
    check_against_spec(sd, spec, IDPFOLD2_TENSORS, IDPFOLD2_PARAMS, IDPFOLD2_CLASSES)
    rows = sum(shape[0] for shape, cls in spec.values() if cls == QUANT)
    assert rows == IDPFOLD2_QUANT_ROWS, rows
    build_idpfold2().load_state_dict(sd, strict=True)  # 0 missing, 0 unexpected vs upstream module

    cfg = load_upstream_config()
    config = {**cfg["model"], "dt": cfg["dt"], "target_pred": cfg["target_pred"],
              "sampling": cfg["sampling"], "schedule": cfg["schedule"],
              "restypes": "ARNDCQEGHILKMFPSTWYV", "coordinate_unit": "nm"}
    source = {"file": args.idpfold2_ckpt.name, "sha256": digest, "doi": IDPFOLD2_DOI,
              "upstream_commit": UPSTREAM_COMMIT}
    assigned: set[str] = set()
    return write_set(model="idpfold2", precision=args.precision, out_root=args.out_dir,
                     shard_mib=args.shard_mib, sd=sd, spec=spec, assigned=assigned, source=source,
                     config=config, groups=idpfold2_groups(sd, spec, args.precision, assigned))


def export_esm2(args) -> Path:
    ckpt = load_esm2_checkpoint(args.esm2_ckpt, allow_unsafe=args.allow_unsafe_esm_checkpoint)
    sd = ckpt["model"]

    spec = esm2_spec()
    if any(k.startswith("encoder.contact_head.") for k in sd):  # not in the 570-tensor main file
        raise AssertionError("contact_head.* found in the main ESM-2 checkpoint; the plan's "
                             "570-tensor accounting (section 2.2) does not hold for this file")
    check_against_spec(sd, spec, ESM2_TENSORS, ESM2_PARAMS, ESM2_CLASSES)
    rows = sum(shape[0] for shape, cls in spec.values() if cls == QUANT)
    assert rows == ESM2_QUANT_ROWS, rows

    reference = esm2_inv_freq()
    source_derived = []
    for key, (_, cls) in spec.items():
        if cls == "derived":
            assert torch.equal(sd[key], reference), f"{key} != float16(1 / 10000^(2m/64))"
            source_derived.append({"name": key, "as": "derived.rot_inv_freq",
                                   "reason": "bit-equal to float16-rounded 1 / 10000^(2m/64), m = 0..31"})
    excluded = [{"name": key, "params": sd[key].numel(),
                 "reason": next(r for p, r in ESM2_EXCLUDE_REASONS.items() if key.startswith(p))}
                for key, (_, cls) in spec.items() if cls == "excluded"]

    _, alphabet = build_esm2()
    config = {"num_layers": ESM2_LAYERS, "embed_dim": ESM2_DIM, "attention_heads": ESM2_HEADS,
              "head_dim": ESM2_DIM // ESM2_HEADS, "ffn_dim": ESM2_FFN, "layer_norm_eps": 1e-5,
              "token_dropout": True, "embed_scale_at_inference": 0.88, "repr_layer": ESM2_LAYERS,
              "alphabet": alphabet.all_toks, "cls_idx": alphabet.cls_idx,
              "padding_idx": alphabet.padding_idx, "eos_idx": alphabet.eos_idx,
              "mask_idx": alphabet.mask_idx, "prepend_bos": alphabet.prepend_bos,
              "append_eos": alphabet.append_eos}
    source = {"file": args.esm2_ckpt.name, "sha256": sha256_file(args.esm2_ckpt),
              "package": "fair-esm", "model_name": "esm2_t33_650M_UR50D"}
    assigned: set[str] = set()
    return write_set(model="esm2", precision=args.precision, out_root=args.out_dir,
                     shard_mib=args.shard_mib, sd=sd, spec=spec, assigned=assigned, source=source,
                     config=config, source_derived=source_derived, excluded=excluded,
                     groups=esm2_groups(sd, spec, args.precision, assigned))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=("idpfold2", "esm2", "all"), default="all")
    ap.add_argument("--idpfold2-ckpt", type=Path, default=IDPFOLD2_CKPT)
    ap.add_argument("--esm2-ckpt", type=Path, default=ESM2_CKPT)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "weights")
    ap.add_argument("--precision", choices=PRECISIONS, default="int8")
    ap.add_argument("--shard-mib", type=int, default=25)
    ap.add_argument("--allow-unsafe-esm-checkpoint", action="store_true",
                    help="fall back to weights_only=False for the ESM-2 checkpoint ONLY, and only "
                         "if the weights_only=True load with the Namespace allowlist fails")
    args = ap.parse_args()
    assert UPSTREAM_REPO.is_dir(), f"upstream repo not found: {UPSTREAM_REPO}"

    if args.model in ("idpfold2", "all"):
        export_idpfold2(args)
    if args.model in ("esm2", "all"):
        export_esm2(args)


if __name__ == "__main__":
    main()
