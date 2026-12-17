"""Shared helpers for the dev-only export / verify / fixture scripts.

Nothing here ships to the browser. The scripts import the upstream IDPFold2
repository unmodified and read the two source checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import torch

assert sys.byteorder == "little", "shards and fixtures are little-endian"

REPO_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_REPO = Path("/tmp/idpfold2-audit/repo")
UPSTREAM_COMMIT = "be66d6ea280e140c87eeac61d6c7d4b33230c310"

IDPFOLD2_CKPT = Path("/tmp/idpfold2-audit/checkpoints/IDPFold2_ema_0.999_260114.pth")
IDPFOLD2_CKPT_SHA256 = "97d158a069336f26c774e2e814d9becdfedbad5c2de33a819881eadfedb856ce"
IDPFOLD2_DOI = "10.5281/zenodo.18239595"
ESM2_CKPT = Path("/home/ruh/.cache/torch/hub/checkpoints/esm2_t33_650M_UR50D.pt")

MANIFEST_FORMAT = "idpfold2-webgpu/weights/1"
PRECISIONS = ("int8", "fp16", "fp32")
SET_NAMES = {"idpfold2": "idpfold2", "esm2": "esm2-650m"}

ESM2_PREFIX = "encoder.sentence_encoder."
ESM2_LAYERS, ESM2_DIM, ESM2_HEADS, ESM2_FFN = 33, 1280, 20, 5120


def log(msg: str) -> None:
    print(msg, flush=True)


def set_dir(root: Path | str, model: str, precision: str) -> Path:
    """weights/idpfold2-int8, weights/esm2-650m-int8, ..."""
    return Path(root) / f"{SET_NAMES[model]}-{precision}"


def sha256_bytes(data) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def tensor_bytes(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().numpy().tobytes()


def rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    """RMS(a - b) / RMS(b), in float64."""
    a, b = a.double(), b.double()
    den = b.pow(2).mean().sqrt().item()
    return (a - b).pow(2).mean().sqrt().item() / den if den > 0 else float("nan")


# --------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------

def load_idpfold2_state_dict(path: Path | str = IDPFOLD2_CKPT) -> dict[str, torch.Tensor]:
    """IDPFold2 is always loaded with weights_only=True. There is no unsafe fallback."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return ckpt["model_state_dict"]


def load_esm2_checkpoint(path: Path | str = ESM2_CKPT, allow_unsafe: bool = False) -> dict:
    """Load the fair-esm checkpoint with weights_only=True.

    fair-esm stores an argparse.Namespace under cfg['model'], which the
    weights-only unpickler rejects unless that one class is allowlisted.
    """
    try:
        with torch.serialization.safe_globals([argparse.Namespace]):
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
        log(f"[esm2] loaded {Path(path).name} with weights_only=True "
            "(safe globals allowlist: argparse.Namespace)")
    except Exception as err:  # noqa: BLE001 - re-raised unless the user opted in
        if not allow_unsafe:
            raise RuntimeError(
                f"weights_only=True load of {path} failed: {err}\n"
                "Pass --allow-unsafe-esm-checkpoint to unpickle it with weights_only=False "
                "(arbitrary code execution; only for a checkpoint you trust)."
            ) from err
        log(f"[esm2] WARNING: UNSAFE LOAD of {Path(path).name} with weights_only=False "
            "(--allow-unsafe-esm-checkpoint). This applies to the ESM-2 checkpoint only.")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)

    cfg = vars(ckpt["cfg"]["model"])
    got = (cfg["encoder_layers"], cfg["encoder_embed_dim"], cfg["encoder_attention_heads"],
           cfg["token_dropout"])
    assert got == (ESM2_LAYERS, ESM2_DIM, ESM2_HEADS, True), f"unexpected ESM-2 cfg: {got}"
    return ckpt


def esm2_inv_freq() -> torch.Tensor:
    """RoPE inverse frequencies exactly as the checkpoint stores them.

    fair-esm builds 1 / 10000^(2m/64) for m = 0..31, but the released buffers went
    through float16 (0.75 instead of 0.749894...), and load_state_dict overwrites the
    freshly built ones. The half-rounded values are therefore the real model.
    """
    exact = 1.0 / (10000 ** (torch.arange(0, 64, 2).float() / 64))
    return exact.half().float()


# --------------------------------------------------------------------------
# Upstream code (imported unmodified)
# --------------------------------------------------------------------------

def _shim_if_missing(name: str, build) -> None:
    if name in sys.modules or importlib.util.find_spec(name) is not None:
        return
    log(f"[shim] '{name}' is not installed; registering a minimal stand-in module")
    build()


def _build_loguru_shim() -> None:
    class _Logger:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: None

    mod = types.ModuleType("loguru")
    mod.logger = _Logger()
    sys.modules["loguru"] = mod


def _build_biotite_shim() -> None:
    # pdb_utils.py imports biotite.structure.io.pdbx at module scope but only
    # to_mmcif() uses it; the Ca-only PDB writers never touch it.
    for name in ("biotite", "biotite.structure", "biotite.structure.io", "biotite.structure.io.pdbx"):
        sys.modules[name] = types.ModuleType(name)
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, sys.modules[name])


def import_upstream(repo: Path | str = UPSTREAM_REPO) -> Path:
    """Make `import src...` resolve to the unmodified upstream repo."""
    repo = Path(repo)
    assert (repo / "src" / "model" / "protein_transformer.py").is_file(), f"not an IDPFold2 repo: {repo}"
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    _shim_if_missing("loguru", _build_loguru_shim)
    _shim_if_missing("biotite", _build_biotite_shim)
    return repo


def load_upstream_config(repo: Path | str = UPSTREAM_REPO) -> dict:
    """src/configs/inference.yaml as a plain dict (model, sampling, schedule, dt, ...)."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.to_container(OmegaConf.load(Path(repo) / "src" / "configs" / "inference.yaml"))
    cfg.pop("defaults", None)
    cfg.pop("hydra", None)
    return cfg


def build_idpfold2(repo: Path | str = UPSTREAM_REPO) -> torch.nn.Module:
    import_upstream(repo)
    from src.model.protein_transformer import ProteinTransformerAF3

    return ProteinTransformerAF3(**load_upstream_config(repo)["model"]).eval()


def build_esm2():
    """A bare ESM-2 650M module plus its alphabet (weights are loaded by the caller)."""
    import esm

    alphabet = esm.data.Alphabet.from_architecture("ESM-1b")
    model = esm.model.esm2.ESM2(num_layers=ESM2_LAYERS, embed_dim=ESM2_DIM,
                                attention_heads=ESM2_HEADS, alphabet=alphabet, token_dropout=True)
    return model.eval(), alphabet


def esm2_module_state_dict(ckpt_model: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Checkpoint key names -> esm.ESM2 module key names (same renaming fair-esm applies)."""
    pattern = re.compile(r"^(encoder\.sentence_encoder\.|encoder\.)")
    return {pattern.sub("", k): v for k, v in ckpt_model.items()}


def load_esm2_weights(model: torch.nn.Module, module_sd: dict[str, torch.Tensor]) -> None:
    """Load encoder weights; only the unused logits / contact heads may be absent."""
    result = model.load_state_dict(module_sd, strict=False)
    stray = [k for k in result.missing_keys if not k.startswith(("lm_head.", "contact_head."))]
    assert not stray and not result.unexpected_keys, (
        f"ESM-2 load mismatch: missing={stray} unexpected={result.unexpected_keys}")


# --------------------------------------------------------------------------
# Exported weight sets (manifest.json + shards)
# --------------------------------------------------------------------------

NP_DTYPES = {"int8": np.int8, "float16": np.float16, "float32": np.float32}


def quantize_rows_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric int8: scale = max|row| / 127 (1.0 for an all-zero row)."""
    assert w.ndim == 2 and w.dtype == torch.float32
    amax = w.abs().amax(dim=1)
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    q = torch.clamp(torch.round(w / scale[:, None]), -127, 127).to(torch.int8)
    return q, scale


class WeightSet:
    """Read-only view of one exported set. Everything is rebuilt from the shards alone."""

    def __init__(self, directory: Path | str):
        self.dir = Path(directory)
        self.manifest_path = self.dir / "manifest.json"
        assert self.manifest_path.is_file(), f"no manifest.json in {self.dir} (run export_idpfold2.py)"
        self.manifest = json.loads(self.manifest_path.read_text())
        assert self.manifest["format"] == MANIFEST_FORMAT, self.manifest["format"]
        self.tensors = {t["name"]: t for t in self.manifest["tensors"]}
        assert len(self.tensors) == len(self.manifest["tensors"]), "duplicate tensor names"
        self._shards: dict[int, np.ndarray] = {}

    def shard(self, index: int) -> np.ndarray:
        if index not in self._shards:
            path = self.dir / self.manifest["shards"][index]["file"]
            self._shards[index] = np.memmap(path, dtype=np.uint8, mode="r")
        return self._shards[index]

    def raw(self, name: str) -> np.ndarray:
        """Stored array, in its stored dtype and (possibly column-padded) layout."""
        t = self.tensors[name]
        data = self.shard(t["shard"])[t["offset"]: t["offset"] + t["bytes"]]
        stored_shape = list(t["shape"])
        if "cols_padded" in t:
            stored_shape[-1] = t["cols_padded"]
        return np.frombuffer(data, dtype=NP_DTYPES[t["dtype"]]).reshape(stored_shape)

    def scale(self, name: str) -> torch.Tensor | None:
        quant = self.tensors[name].get("quant")
        return torch.from_numpy(self.raw(quant["scale"]).copy()) if quant else None

    def dequantized(self, name: str) -> torch.Tensor:
        """FP32 tensor in the source shape: dequantized, and with padded columns removed."""
        t = self.tensors[name]
        w = torch.from_numpy(self.raw(name)[..., : t["shape"][-1]].astype(np.float32))
        scale = self.scale(name)
        return w * scale[:, None] if scale is not None else w

    def source_state_dict(self) -> dict[str, torch.Tensor]:
        """name -> FP32 tensor for every tensor that came from the checkpoint."""
        return {n: self.dequantized(n) for n, t in self.tensors.items() if t["source"] == "checkpoint"}

    def esm2_module_state_dict(self) -> dict[str, torch.Tensor]:
        """Rebuilt esm.ESM2 state dict: exported tensors plus the derived RoPE buffers."""
        sd = self.source_state_dict()
        inv_freq = self.dequantized("derived.rot_inv_freq")
        for entry in self.manifest["accounting"]["source_derived"]:
            sd[entry["name"]] = inv_freq.clone()
        return esm2_module_state_dict(sd)
