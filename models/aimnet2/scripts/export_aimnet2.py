#!/usr/bin/env python3
"""Export AIMNet2 wB97M-D3 (official MIT Hugging Face release) to aimnet2-webgpu shards.

Source (pinned):
    https://huggingface.co/isayevlab/aimnet2-wb97m-d3  @ 9f251a1400101048e2a71f4d28e3c5116bde18eb
    ensemble_{0..3}.safetensors + config.json
    aimnet/dftd3_data.pt from github.com/isayevlab/aimnetcentral @ 048d4008d802c57123491f9f24440e6e9d90a27f

Output (default ./weights, never committed to git):
    manifest.json     format "aimnet2-webgpu-v1": metadata, SHA-256 + size per shard, tensor directory
    member_{0..3}.bin every tensor of one ensemble member; network tensors in FP32, the
                      self-atomic energies (SAE) in FP64. Values are copied byte-for-byte.
    d3_table.bin      FP64 DFT-D3 reference data restricted to the 14 implemented elements

Every tensor in every safetensors file must be accounted for (0 missing, 0 unexpected,
exactly 2,205,594 elements per member) and the written shards are reloaded and compared
bit-for-bit against the sources before the script exits.

Usage:
    python scripts/export_aimnet2.py --hf-dir /path/to/hf/snapshot --d3-pt /path/to/dftd3_data.pt
    python scripts/export_aimnet2.py            # downloads the pinned revision with urllib

Requires numpy and (only to read dftd3_data.pt) torch.
"""
import argparse
import hashlib
import json
import struct
import sys
import urllib.request
from pathlib import Path

import numpy as np

FORMAT = "aimnet2-webgpu-v1"
HF_REPO = "isayevlab/aimnet2-wb97m-d3"
HF_REV = "9f251a1400101048e2a71f4d28e3c5116bde18eb"
CODE_REPO = "isayevlab/aimnetcentral"
CODE_REV = "048d4008d802c57123491f9f24440e6e9d90a27f"
N_MEMBERS = 4
MAX_SHARD_BYTES = 25_000_000
ELEMENTS_PER_MEMBER = 2_205_594
IMPLEMENTED_SPECIES = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53]
D3_CUTOFF = 15.0
D3_SMOOTHING = 0.2

# name -> (shape, dtype). This is the complete tensor inventory of one member.
EXPECTED = {
    "aev.rc_s": ((), "float32"),
    "aev.eta_s": ((), "float32"),
    "aev.shifts_s": ((16,), "float32"),
    "aev.rc_v": ((), "float32"),
    "aev.eta_v": ((), "float32"),
    "aev.shifts_v": ((16,), "float32"),
    "afv.weight": ((64, 256), "float32"),
    "conv_a.agh": ((16, 16, 12), "float32"),
    "conv_q.agh": ((1, 16, 12), "float32"),
    "outputs.atomic_shift.shifts.weight": ((64, 1), "float64"),
    "outputs.srcoulomb.rc": ((), "float32"),
}
MLP_DIMS = {
    "mlps.0": [704, 512, 380, 258],
    "mlps.1": [733, 512, 380, 258],
    "mlps.2": [733, 512, 380, 380, 256],
    "outputs.energy_mlp.mlp": [256, 128, 128, 1],
}
# Trailing GELU after the last linear layer (aimnet `last_linear: False`). Not visible in shapes.
MLP_FINAL_ACT = {"mlps.0": False, "mlps.1": True, "mlps.2": True, "outputs.energy_mlp.mlp": False}
for _prefix, _dims in MLP_DIMS.items():
    for _k in range(len(_dims) - 1):
        EXPECTED[f"{_prefix}.{2 * _k}.weight"] = ((_dims[_k + 1], _dims[_k]), "float32")
        EXPECTED[f"{_prefix}.{2 * _k}.bias"] = ((_dims[_k + 1],), "float32")

ST_DTYPES = {"F32": "float32", "F64": "float64"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_safetensors(path: Path) -> dict:
    """Minimal strict safetensors reader: every byte of the data section must belong to one tensor."""
    raw = path.read_bytes()
    (hlen,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + hlen])
    header.pop("__metadata__", None)
    data = raw[8 + hlen :]
    out, covered = {}, 0
    for name, info in header.items():
        if info["dtype"] not in ST_DTYPES:
            raise SystemExit(f"{path.name}: tensor {name} has unsupported dtype {info['dtype']}")
        lo, hi = info["data_offsets"]
        arr = np.frombuffer(data[lo:hi], dtype=np.dtype(ST_DTYPES[info["dtype"]]).newbyteorder("<"))
        out[name] = arr.reshape(info["shape"])
        covered += hi - lo
    if covered != len(data):
        raise SystemExit(f"{path.name}: {len(data) - covered} bytes of the data section belong to no tensor")
    return out


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        with urllib.request.urlopen(url) as r:
            dest.write_bytes(r.read())
    return dest


def account(tensors: dict, label: str) -> None:
    """Strict 100% accounting of one member against EXPECTED."""
    unexpected = sorted(set(tensors) - set(EXPECTED))
    unaccounted = sorted(set(EXPECTED) - set(tensors))
    if unexpected or unaccounted:
        raise SystemExit(f"{label}: unexpected tensors {unexpected}, missing tensors {unaccounted}")
    for name, (shape, dtype) in EXPECTED.items():
        t = tensors[name]
        if tuple(t.shape) != tuple(shape) or t.dtype.name != dtype:
            raise SystemExit(f"{label}: {name} is {t.shape} {t.dtype}, expected {shape} {dtype}")
    n = sum(int(t.size) for t in tensors.values())
    if n != ELEMENTS_PER_MEMBER:
        raise SystemExit(f"{label}: {n} elements, expected {ELEMENTS_PER_MEMBER}")
    print(f"{label}: {len(tensors)} tensors, {n:,} elements, 0 unaccounted, 0 unexpected")


def pack(tensors: dict, order: list) -> tuple:
    """Concatenate tensors little-endian; each tensor starts on a multiple of its item size."""
    blob, directory = bytearray(), {}
    for name in order:
        t = tensors[name]  # tobytes() is C-order; 0-d tensors keep shape []
        blob.extend(b"\0" * (-len(blob) % t.dtype.itemsize))
        b = t.astype(t.dtype.newbyteorder("<"), copy=False).tobytes()
        directory[name] = {"offset": len(blob), "length": len(b), "shape": list(t.shape), "dtype": t.dtype.name}
        blob.extend(b)
    return bytes(blob), directory


def unpack(blob: bytes, directory: dict) -> dict:
    return {
        name: np.frombuffer(blob[d["offset"] : d["offset"] + d["length"]], dtype=np.dtype(d["dtype"]).newbyteorder("<")).reshape(d["shape"])
        for name, d in directory.items()
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-dir", type=Path, help="local directory holding config.json and ensemble_{0..3}.safetensors")
    ap.add_argument("--d3-pt", type=Path, help="local aimnet/dftd3_data.pt")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "weights")
    ap.add_argument("--cache-dir", type=Path, default=Path(__file__).resolve().parent.parent / ".cache" / "upstream")
    args = ap.parse_args()

    hf_files = ["config.json"] + [f"ensemble_{i}.safetensors" for i in range(N_MEMBERS)]
    if args.hf_dir:
        hf = {f: args.hf_dir / f for f in hf_files}
    else:
        hf = {f: fetch(f"https://huggingface.co/{HF_REPO}/resolve/{HF_REV}/{f}", args.cache_dir / HF_REV / f) for f in hf_files}
    d3_pt = args.d3_pt or fetch(
        f"https://raw.githubusercontent.com/{CODE_REPO}/{CODE_REV}/aimnet/dftd3_data.pt", args.cache_dir / CODE_REV / "dftd3_data.pt"
    )

    config = json.loads(hf["config.json"].read_text())
    if config["implemented_species"] != IMPLEMENTED_SPECIES:
        raise SystemExit(f"config.json implemented_species changed: {config['implemented_species']}")
    if config["ensemble_size"] != N_MEMBERS or config["cutoff"] != 5.0 or not config["needs_dispersion"]:
        raise SystemExit("config.json does not describe the 4-member wb97m-d3 model this exporter was written for")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    shards, members, sources = {}, [], {}
    order = sorted(n for n in EXPECTED if EXPECTED[n][1] == "float32") + sorted(n for n in EXPECTED if EXPECTED[n][1] == "float64")
    total = 0
    for i in range(N_MEMBERS):
        src = hf[f"ensemble_{i}.safetensors"]
        tensors = read_safetensors(src)
        account(tensors, src.name)
        sources[i] = tensors
        rc = float(tensors["outputs.srcoulomb.rc"])
        if rc != config["coulomb_sr_rc"] or float(tensors["aev.rc_s"]) != config["cutoff"]:
            raise SystemExit(f"{src.name}: cutoffs disagree with config.json")
        sae = tensors["outputs.atomic_shift.shifts.weight"].ravel()
        if not np.all(np.isfinite(sae[IMPLEMENTED_SPECIES])) or not np.all(np.isfinite(tensors["afv.weight"][IMPLEMENTED_SPECIES])):
            raise SystemExit(f"{src.name}: non-finite parameters for an implemented element")
        blob, directory = pack(tensors, order)
        name = f"member_{i}.bin"
        (args.out_dir / name).write_bytes(blob)
        shards[name] = {"bytes": len(blob), "sha256": sha256(blob)}
        members.append({
            "index": i,
            "name": config["member_names"][i],
            "shard": name,
            "source_file": src.name,
            "source_sha256": sha256(src.read_bytes()),
            "elements": ELEMENTS_PER_MEMBER,
            "tensors": directory,
        })
        total += ELEMENTS_PER_MEMBER
    if total != N_MEMBERS * ELEMENTS_PER_MEMBER:
        raise SystemExit("ensemble element count mismatch")

    # DFT-D3 reference data, restricted to the implemented elements, widened (exactly) to FP64.
    import torch

    d3raw = torch.load(d3_pt, weights_only=True)
    idx = np.array(IMPLEMENTED_SPECIES)
    d3 = {
        "c6ab": d3raw["c6ab"].numpy().astype(np.float64)[idx][:, idx],
        "rcov": d3raw["rcov"].numpy().astype(np.float64)[idx],
        "r4r2": d3raw["r4r2"].numpy().astype(np.float64)[idx],
    }
    n_sp = len(idx)
    assert d3["c6ab"].shape == (n_sp, n_sp, 5, 5, 3) and d3["rcov"].shape == (n_sp,) and d3["r4r2"].shape == (n_sp,)
    assert all(np.all(np.isfinite(v)) for v in d3.values())
    d3_blob, d3_dir = pack(d3, ["c6ab", "rcov", "r4r2"])
    (args.out_dir / "d3_table.bin").write_bytes(d3_blob)
    shards["d3_table.bin"] = {"bytes": len(d3_blob), "sha256": sha256(d3_blob)}

    for name, meta in shards.items():
        if meta["bytes"] > MAX_SHARD_BYTES:
            raise SystemExit(f"{name} is {meta['bytes']} bytes (> {MAX_SHARD_BYTES})")

    manifest = {
        "format": FORMAT,
        "model": config["family_name"],
        "precision": "fp32",
        "upstream": {
            "weights_repo": f"https://huggingface.co/{HF_REPO}",
            "weights_revision": HF_REV,
            "code_repo": f"https://github.com/{CODE_REPO}",
            "code_revision": CODE_REV,
            "d3_data_file": "aimnet/dftd3_data.pt",
            "d3_data_sha256": sha256(Path(d3_pt).read_bytes()),
            "license": "MIT",
            "authors": "Roman Zubatyuk, Olexandr Isayev et al. (Isayev Lab, Carnegie Mellon University)",
            "citation": "Anstine, Zubatyuk, Isayev, Chem. Sci. 2025, doi:10.1039/D4SC08572H",
        },
        "implemented_species": IMPLEMENTED_SPECIES,
        "cutoff": config["cutoff"],
        "coulomb_sr_rc": config["coulomb_sr_rc"],
        "coulomb_sr_envelope": config["coulomb_sr_envelope"],
        "d3_params": {**{k: config["d3_params"][k] for k in ("s6", "s8", "a1", "a2")}, "cutoff": D3_CUTOFF, "smoothing": D3_SMOOTHING},
        "units": {"energy": "eV", "length": "angstrom", "charge": "e"},
        "architecture": {
            "nfeature": 16,
            "nshifts": 16,
            "ncomb_v": 12,
            "aim_size": 256,
            "max_z": 64,
            "mlps": [{"prefix": p, "dims": MLP_DIMS[p], "final_activation": MLP_FINAL_ACT[p], "activation": "gelu-erf"} for p in MLP_DIMS],
        },
        "ensemble_size": N_MEMBERS,
        "elements_per_member": ELEMENTS_PER_MEMBER,
        "total_elements": total,
        "members": members,
        "d3_table": {"shard": "d3_table.bin", "species": IMPLEMENTED_SPECIES, "tensors": d3_dir},
        "shards": shards,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")

    # ---- round trip: reload everything from disk through the manifest only ----
    m = json.loads((args.out_dir / "manifest.json").read_text())
    assert m["format"] == FORMAT
    reloaded_elements = 0
    for member in m["members"]:
        blob = (args.out_dir / member["shard"]).read_bytes()
        meta = m["shards"][member["shard"]]
        assert len(blob) == meta["bytes"] <= MAX_SHARD_BYTES and sha256(blob) == meta["sha256"], member["shard"]
        back = unpack(blob, member["tensors"])
        src = sources[member["index"]]
        assert set(back) == set(src) == set(EXPECTED)
        spans = sorted((d["offset"], d["offset"] + d["length"]) for d in member["tensors"].values())
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:])) and spans[-1][1] == len(blob), "overlapping tensors"
        for name, t in src.items():
            b = back[name]
            assert b.dtype.name == t.dtype.name and b.shape == t.shape, name
            assert b.tobytes() == t.tobytes(), f"{member['shard']}:{name} differs after round trip"
            reloaded_elements += b.size
    assert reloaded_elements == N_MEMBERS * ELEMENTS_PER_MEMBER == 8_822_376, reloaded_elements
    blob = (args.out_dir / m["d3_table"]["shard"]).read_bytes()
    assert sha256(blob) == m["shards"]["d3_table.bin"]["sha256"]
    back = unpack(blob, m["d3_table"]["tensors"])
    for name, t in d3.items():
        assert back[name].tobytes() == t.tobytes(), name
    assert np.array_equal(back["c6ab"].astype(np.float32), d3raw["c6ab"].numpy()[idx][:, idx])

    print(f"round trip OK: {reloaded_elements:,} elements in {N_MEMBERS} members reloaded bit-for-bit")
    for name, meta in shards.items():
        print(f"  {name:14s} {meta['bytes']:>10,} B  sha256 {meta['sha256']}")
    print(f"wrote {args.out_dir}/manifest.json")


if __name__ == "__main__":
    sys.exit(main())
