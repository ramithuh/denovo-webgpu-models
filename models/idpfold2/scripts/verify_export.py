#!/usr/bin/env python
"""Verify exported weight sets against their manifests and the source checkpoints.

    python scripts/verify_export.py --precision int8

Structural checks use only manifest.json and the shards. The round trip then
rebuilds the IDPFold2 state dict (strict load into the upstream module) and the
ESM-2 encoder, and compares both with the original checkpoints.
"""
from __future__ import annotations

import argparse
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from _common import (
    ESM2_CKPT, IDPFOLD2_CKPT, IDPFOLD2_CKPT_SHA256, MANIFEST_FORMAT, NP_DTYPES, PRECISIONS,
    REPO_ROOT, WeightSet, build_esm2, build_idpfold2, esm2_inv_freq, esm2_module_state_dict,
    import_upstream, load_esm2_checkpoint, load_esm2_weights, load_idpfold2_state_dict, log,
    set_dir, sha256_bytes, sha256_file, tensor_bytes,
)

QUANT_DTYPE = {"int8": "int8", "fp16": "float16", "fp32": "float32"}
SOURCES = ("checkpoint", "quant_scale", "derived")


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


# --------------------------------------------------------------------------
# Structure: shards, byte ranges, accounting
# --------------------------------------------------------------------------

def verify_structure(ws: WeightSet, model: str, precision: str) -> None:
    m = ws.manifest
    check(m["format"] == MANIFEST_FORMAT, f"format {m['format']}")
    check((m["model"], m["precision"]) == (model, precision), "manifest model / precision mismatch")
    limit = m["shard_limit_bytes"]

    for shard in m["shards"]:
        path = ws.dir / shard["file"]
        size = path.stat().st_size
        check(size == shard["bytes"], f"{shard['file']}: {size} B on disk, manifest says {shard['bytes']}")
        check(size <= limit, f"{shard['file']}: {size} B exceeds the {limit} B limit")
        check(sha256_file(path) == shard["sha256"], f"{shard['file']}: SHA-256 mismatch")
    extra = {p.name for p in ws.dir.glob("*.bin")} - {s["file"] for s in m["shards"]}
    check(not extra, f"shards on disk but not in the manifest: {sorted(extra)}")
    check(m["total_bytes"] == sum(s["bytes"] for s in m["shards"]), "total_bytes mismatch")

    by_shard: dict[int, list[dict]] = defaultdict(list)
    for t in m["tensors"]:
        check(t["source"] in SOURCES, f"{t['name']}: source {t['source']}")
        check(0 <= t["shard"] < len(m["shards"]), f"{t['name']}: shard index {t['shard']}")
        stored = list(t["shape"])
        if "cols_padded" in t:
            check(t["cols_padded"] % 4 == 0 and 0 <= t["cols_padded"] - stored[-1] < 4,
                  f"{t['name']}: cols_padded {t['cols_padded']}")
            stored[-1] = t["cols_padded"]
        expected = math.prod(stored) * np.dtype(NP_DTYPES[t["dtype"]]).itemsize
        check(t["bytes"] == expected, f"{t['name']}: {t['bytes']} B, shape implies {expected}")
        check(t["offset"] % 4 == 0, f"{t['name']}: offset {t['offset']} is not 4-byte aligned")
        check(t["offset"] + t["bytes"] <= m["shards"][t["shard"]]["bytes"], f"{t['name']}: out of bounds")
        if "quant" in t:
            scale = ws.tensors.get(t["quant"]["scale"])
            check(t["dtype"] == "int8" and t["quant"]["scheme"] == "per_row_symmetric", t["name"])
            check(scale is not None and scale["source"] == "quant_scale"
                  and scale["shape"] == [t["shape"][0]], f"{t['name']}: bad row-scale entry")
        else:
            check(t["dtype"] != "int8", f"{t['name']}: int8 without row scales")
        by_shard[t["shard"]].append(t)

    for index, shard in enumerate(m["shards"]):
        end = 0
        for t in sorted(by_shard[index], key=lambda t: t["offset"]):
            check(t["offset"] >= end, f"{t['name']}: overlaps the previous tensor in shard {index}")
            check(t["offset"] - end < 4, f"{t['name']}: {t['offset'] - end} B gap in shard {index}")
            end = t["offset"] + t["bytes"]
        check(end == shard["bytes"], f"{shard['file']}: {shard['bytes'] - end} trailing bytes")

    acc = m["accounting"]
    exported = [t for t in m["tensors"] if t["source"] == "checkpoint"]
    names = [t["name"] for t in exported] + [e["name"] for e in acc["source_derived"] + acc["excluded"]]
    check(len(names) == len(set(names)), "a source tensor has more than one disposition")
    unaccounted = acc["source_tensors"] - len(names)
    check(unaccounted == 0 and acc["unaccounted"] == 0, f"{unaccounted} unaccounted tensors")
    check(acc["exported"] == len(exported), "accounting.exported mismatch")
    check(all(e.get("reason") for e in acc["source_derived"] + acc["excluded"]), "disposition without a reason")
    params = (sum(math.prod(t["shape"]) for t in exported)
              + sum(e["params"] for e in acc["excluded"])
              + sum(math.prod(ws.tensors[e["as"]]["shape"]) for e in acc["source_derived"]))
    check(params == acc["source_params"], f"params {params} != {acc['source_params']}")
    scales = sum(t["source"] == "quant_scale" for t in m["tensors"])
    check(scales == sum("quant" in t for t in m["tensors"]), "row-scale count mismatch")

    log(f"[{model}] structure OK: {len(m['shards'])} shards ({m['total_bytes']:,} B, largest "
        f"{max(s['bytes'] for s in m['shards']):,} <= {limit:,}), {len(m['tensors'])} entries, "
        f"SHA-256 + bounds + overlap clean")
    log(f"[{model}] accounting OK: {acc['source_tensors']} = {len(exported)} exported + "
        f"{len(acc['source_derived'])} derived + {len(acc['excluded'])} excluded, 0 unaccounted, "
        f"{params:,} params")


# --------------------------------------------------------------------------
# Round trip against the source checkpoint
# --------------------------------------------------------------------------

def tensor_class(name: str) -> str:
    """'...layers.3.fc1.weight' -> 'fc1.weight'; indices are dropped."""
    parts = [p for p in name.split(".") if not p.isdigit()]
    return ".".join(parts[-2:])


def compare_with_source(ws: WeightSet, source: dict[str, torch.Tensor], model: str,
                        precision: str) -> dict[str, torch.Tensor]:
    """Compare every exported tensor with the checkpoint. Returns the rebuilt FP32 tensors."""
    rebuilt = ws.source_state_dict()
    check(set(rebuilt) <= set(source), "exported tensor that is not in the checkpoint")
    stats: dict[str, dict] = defaultdict(lambda: {"n": 0, "max_abs": 0.0, "err2": 0.0, "ref2": 0.0})
    exact = 0

    for name, got in rebuilt.items():
        t, ref = ws.tensors[name], source[name]
        check(got.shape == ref.shape and got.dtype == torch.float32, f"{name}: shape / dtype")
        check(t["src_sha256"] == sha256_bytes(tensor_bytes(ref)), f"{name}: src_sha256 mismatch")
        if "cols_padded" in t:
            check(not ws.raw(name)[..., t["shape"][-1]:].any(), f"{name}: non-zero padding columns")

        if "quant" in t:
            q, scale = ws.raw(name), ws.scale(name)
            amax = ref.abs().amax(dim=1)
            check(int(q.min()) >= -127, f"{name}: -128 in a symmetric int8 tensor")
            check(torch.equal(scale, torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))),
                  f"{name}: row scales are not max|row| / 127")
            # FP32 rounding of w / scale (up to 127) can push a tie a few 1e-5 past half a step.
            check(bool(((got - ref).abs() <= 0.5 * scale[:, None] * (1 + 1e-4)).all()),
                  f"{name}: error exceeds half a quantization step")
        elif t["dtype"] == "float16":
            check(torch.equal(got, ref.half().float()), f"{name}: not the nearest float16")
        else:
            check(torch.equal(got, ref), f"{name}: FP32 tensor is not bit-exact")
            exact += 1
            if t["dtype"] == "float32" and "cols_padded" not in t:
                continue  # never-quantized class; nothing to tabulate

        row = stats[tensor_class(name)]
        diff = (got - ref).double()
        row["n"] += 1
        row["max_abs"] = max(row["max_abs"], diff.abs().max().item())
        row["err2"] += diff.pow(2).sum().item()
        row["ref2"] += ref.double().pow(2).sum().item()

    log(f"[{model}] round trip vs checkpoint: {len(rebuilt)} tensors, {exact} bit-exact FP32")
    log(f"[{model}]   {'class (' + QUANT_DTYPE[precision] + ')':<34}{'n':>4}{'max abs':>12}{'relRMS':>12}")
    for cls, row in sorted(stats.items()):
        rel = math.sqrt(row["err2"] / row["ref2"]) if row["ref2"] else 0.0
        log(f"[{model}]   {cls:<34}{row['n']:>4}{row['max_abs']:>12.3e}{rel:>12.3e}")
    return rebuilt


def verify_idpfold2(ws: WeightSet, ckpt: Path, precision: str) -> None:
    check(ws.manifest["source"]["sha256"] == IDPFOLD2_CKPT_SHA256, "manifest source SHA-256")
    check(sha256_file(ckpt) == IDPFOLD2_CKPT_SHA256, "IDPFold2 checkpoint SHA-256")
    source = load_idpfold2_state_dict(ckpt)
    rebuilt = compare_with_source(ws, source, "idpfold2", precision)
    check(list(rebuilt) and set(rebuilt) == set(source), "rebuilt state dict != checkpoint key set")

    padded = ws.tensors["init_repr_factory.linear_out.weight"]
    check(padded["shape"] == [768, 405] and padded["cols_padded"] == 408, "405 -> 408 padding record")
    check(tuple(rebuilt["init_repr_factory.linear_out.weight"].shape) == (768, 405), "unpad 408 -> 405")

    model = build_idpfold2()
    result = model.load_state_dict(rebuilt, strict=True)
    check(not result.missing_keys and not result.unexpected_keys, "strict load reported key drift")
    log(f"[idpfold2] strict=True load into upstream ProteinTransformerAF3 OK "
        f"({len(rebuilt)} tensors, {sum(v.numel() for v in rebuilt.values()):,} params)")

    from src.model.flow_matching.r3flow import R3NFlowMatcher
    from src.utils.idx_emb_utils import get_index_embedding, get_time_embedding

    ts = R3NFlowMatcher(zero_com=True, scale_ref=1.0).get_schedule(mode="log", nsteps=200, p1=2.0)
    expected = {"derived.idx_emb": get_index_embedding(torch.arange(1024), edim=128),
                "derived.ts_log_p2_n200": ts,
                "derived.time_emb_n200": get_time_embedding(ts[:-1], edim=256),
                "derived.dist_bin_limits": torch.linspace(0.1, 3.0, 63)}
    derived = {n for n, t in ws.tensors.items() if t["source"] == "derived"}
    check(derived == set(expected), f"derived tensor set: {sorted(derived)}")
    for name, ref in expected.items():
        check(torch.equal(ws.dequantized(name), ref), f"{name}: differs from the PyTorch FP32 table")
    log(f"[idpfold2] {len(expected)} derived tables bit-equal to PyTorch FP32")


def verify_esm2(ws: WeightSet, ckpt: Path, precision: str, allow_unsafe: bool) -> None:
    check(ws.manifest["source"]["sha256"] == sha256_file(ckpt), "manifest source SHA-256 != ESM-2 checkpoint")
    source = load_esm2_checkpoint(ckpt, allow_unsafe=allow_unsafe)["model"]
    compare_with_source(ws, source, "esm2", precision)

    acc = ws.manifest["accounting"]
    check(torch.equal(ws.dequantized("derived.rot_inv_freq"), esm2_inv_freq()), "derived.rot_inv_freq")
    for entry in acc["source_derived"]:
        check(torch.equal(source[entry["name"]], ws.dequantized(entry["as"])), f"{entry['name']}: derived value")
    for entry in acc["excluded"]:
        check(entry["name"].startswith(("encoder.lm_head.", "encoder.contact_head.")),
              f"{entry['name']}: only the logits / contact heads may be excluded")
        check(source[entry["name"]].numel() == entry["params"], f"{entry['name']}: params")

    module_sd = ws.esm2_module_state_dict()
    reference_sd = {k: v for k, v in esm2_module_state_dict(source).items()
                    if not k.startswith(("lm_head.", "contact_head."))}
    check(set(module_sd) == set(reference_sd), "rebuilt encoder key set != checkpoint encoder key set")
    model, _ = build_esm2()
    load_esm2_weights(model, module_sd)
    log(f"[esm2] encoder rebuilt and loaded into esm.ESM2 ({len(module_sd)} tensors incl. "
        f"{len(acc['source_derived'])} RoPE buffers; {len(acc['excluded'])} lm_head tensors excluded)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=("idpfold2", "esm2", "all"), default="all")
    ap.add_argument("--weights-dir", type=Path, default=REPO_ROOT / "weights")
    ap.add_argument("--precision", choices=PRECISIONS, default="int8")
    ap.add_argument("--idpfold2-ckpt", type=Path, default=IDPFOLD2_CKPT)
    ap.add_argument("--esm2-ckpt", type=Path, default=ESM2_CKPT)
    ap.add_argument("--allow-unsafe-esm-checkpoint", action="store_true",
                    help="same ESM-2-only fallback as export_idpfold2.py")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    if args.model in ("idpfold2", "all"):
        import_upstream()
        ws = WeightSet(set_dir(args.weights_dir, "idpfold2", args.precision))
        verify_structure(ws, "idpfold2", args.precision)
        verify_idpfold2(ws, args.idpfold2_ckpt, args.precision)
    if args.model in ("esm2", "all"):
        ws = WeightSet(set_dir(args.weights_dir, "esm2", args.precision))
        verify_structure(ws, "esm2", args.precision)
        verify_esm2(ws, args.esm2_ckpt, args.precision, args.allow_unsafe_esm_checkpoint)
    log("VERIFY OK")


if __name__ == "__main__":
    main()
