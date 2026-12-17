#!/usr/bin/env python3
"""Build test/fixtures/oracle.json with the real upstream PyTorch AIMNet2Calculator.

All four wB97M-D3 members (aimnet2_wb97m_d3_{0..3}.pt, upstream v2 checkpoints) are evaluated
on RDKit ETKDG + MMFF geometries (fixed seeds). Coordinates are rounded to float32 before
they are stored so PyTorch and the JS/WGSL engines see bit-identical inputs.

Stored per molecule:
    member0   energy, energyNoSae, d3 (energy difference vs a needs_dispersion=False calculator),
              forces, charges
    members   per-member total energies
    ensemble  mean energy / forces / charges over the 4 members and their population
              standard deviations (numpy ddof=0)
Stored per relaxation (member 0): distorted start, relaxed geometry, relaxed energies, fmax.
Also stores a scipy erf table used to validate the JS and WGSL erf implementations.

Usage (CPU only; keep Warp off the GPU):
    CUDA_VISIBLE_DEVICES="" python scripts/generate_oracle.py \
        --models-dir /tmp/aimnet2-audit/models/v2 --out test/fixtures/oracle.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.optimize import minimize
from scipy.special import erf

from aimnet.calculators import AIMNet2Calculator

# name -> (SMILES, embedding seed)
MOLECULES = {
    "aspirin": ("CC(=O)Oc1ccccc1C(=O)O", 7),
    "pyridinium": ("c1cc[nH+]cc1", 7),
    "acetate": ("CC(=O)[O-]", 7),
    "glycine_zw": ("[NH3+]CC(=O)[O-]", 7),
    "halo_methane": ("FC(Cl)(Br)I", 7),
    "halo_aryl": ("Fc1c(Cl)cc(Br)c(I)c1", 7),
    "organo_sp": ("COP(=O)(OC)SC", 7),
    "organo_bsi": ("C[Si](C)(C)CB(O)O", 7),
    "organo_asse": ("C[As](C)CC[Se]C", 7),
    "imatinib": ("Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1", 7),
}
# name -> (source molecule, sigma of the Gaussian displacement in angstrom, rng seed)
RELAXATIONS = {
    "halo_methane_distorted": ("halo_methane", 0.10, 11),
    "acetate_distorted": ("acetate", 0.10, 12),
    "aspirin_distorted": ("aspirin", 0.08, 13),
}
RELAX_FMAX = 1e-4  # eV/A, max per-atom force norm


def build(smiles, seed):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(mol, randomSeed=seed) != 0:
        raise RuntimeError(f"embedding failed for {smiles}")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
        ff = "MMFF94"
    elif AllChem.UFFHasAllMoleculeParams(mol):
        AllChem.UFFOptimizeMolecule(mol, maxIters=500)
        ff = "UFF"
    else:
        ff = "ETKDG"
    numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    coords = mol.GetConformer().GetPositions().astype(np.float32)
    return numbers, coords, Chem.GetFormalCharge(mol), ff, Chem.MolToMolBlock(mol)


def run(calc, numbers, coords, charge):
    out = calc(
        {"coord": torch.tensor(np.asarray(coords), dtype=torch.float32), "numbers": torch.tensor(numbers), "charge": torch.tensor([float(charge)])},
        forces=True,
    )
    return (
        float(out["energy"].detach().double().item()),
        out["forces"].detach().double().numpy().reshape(-1, 3),
        out["charges"].detach().double().numpy().reshape(-1),
    )


def fmax_of(forces):
    return float(np.sqrt((forces * forces).sum(1)).max())


def relax(calc, sae, numbers, start, charge):
    """Member-0 relaxation on the SAE-free float64 energy: SciPy L-BFGS-B, then (only if the
    float32 energy noise stalls the line search above RELAX_FMAX) a force-only BFGS polish."""
    n = len(numbers)
    e_sae = float(sae[numbers].sum())

    def fun(x):
        e, f, _ = run(calc, numbers, x.reshape(n, 3), charge)
        return e - e_sae, -f.ravel()

    res = minimize(fun, start.astype(np.float64).ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 2000, "ftol": 0.0, "gtol": 0.0, "maxcor": 20, "maxls": 40})
    x = res.x.copy()
    e, f, q = run(calc, numbers, x.reshape(n, 3), charge)
    nfev, polish = int(res.nfev), 0
    if fmax_of(f) >= RELAX_FMAX:
        h = np.eye(3 * n) * 70.0  # ASE-style BFGS: Hessian guess 70 eV/A^2, forces only
        g = -f.ravel()
        while fmax_of(f) >= RELAX_FMAX and polish < 2000:
            w, v = np.linalg.eigh(h)
            step = -(v @ ((v.T @ g) / np.abs(w)))
            longest = np.sqrt((step.reshape(n, 3) ** 2).sum(1)).max()
            if longest > 0.04:
                step *= 0.04 / longest
            x_new = x + step
            e, f, q = run(calc, numbers, x_new.reshape(n, 3), charge)
            g_new = -f.ravel()
            s, y = x_new - x, g_new - g
            if abs(s @ y) > 1e-14:
                hs = h @ s
                h = h + np.outer(y, y) / (s @ y) - np.outer(hs, hs) / (s @ hs)
            x, g = x_new, g_new
            polish += 1
    coords = x.reshape(n, 3).astype(np.float32)
    e, f, q = run(calc, numbers, coords, charge)
    if fmax_of(f) >= RELAX_FMAX:
        raise RuntimeError(f"relaxation stopped at fmax={fmax_of(f):.2e} eV/A")
    return coords, e, e - e_sae, f, q, nfev + polish


def tolist(a):
    return np.asarray(a, dtype=np.float64).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", type=Path, default=Path("/tmp/aimnet2-audit/models/v2"))
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "test" / "fixtures" / "oracle.json")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)

    paths = [args.models_dir / f"aimnet2_wb97m_d3_{i}.pt" for i in range(4)]
    calcs = [AIMNet2Calculator(str(p), device="cpu") for p in paths]
    calc0_nod3 = AIMNet2Calculator(str(paths[0]), device="cpu", needs_dispersion=False)
    saes = [c.model.outputs.atomic_shift.shifts.weight.detach().double().numpy().ravel() for c in calcs]

    molecules = {}
    for name, (smiles, seed) in MOLECULES.items():
        numbers, coords, charge, ff, molblock = build(smiles, seed)
        z = np.array(numbers)
        results = [run(c, numbers, coords, charge) for c in calcs]
        e = np.array([r[0] for r in results])
        f = np.stack([r[1] for r in results])
        q = np.stack([r[2] for r in results])
        e_nod3 = run(calc0_nod3, numbers, coords, charge)[0]
        molecules[name] = {
            "smiles": smiles,
            "geometry": f"RDKit ETKDG(seed={seed}) + {ff}",
            "molblock": molblock,
            "numbers": numbers,
            "coords": tolist(coords),
            "charge": charge,
            "member0": {
                "energy": e[0],
                "energyNoSae": e[0] - float(saes[0][z].sum()),
                "d3": e[0] - e_nod3,
                "forces": tolist(f[0]),
                "charges": tolist(q[0]),
            },
            "members": [{"energy": float(e[i]), "energyNoSae": float(e[i] - saes[i][z].sum())} for i in range(4)],
            "ensemble": {
                "energy": float(e.mean()),
                "energyStd": float(e.std(ddof=0)),
                "forces": tolist(f.mean(0)),
                "forcesStd": tolist(f.std(0, ddof=0)),
                "charges": tolist(q.mean(0)),
                "chargesStd": tolist(q.std(0, ddof=0)),
            },
        }
        print(f"{name:14s} N={len(numbers):3d} Q={charge:+d} {ff:7s} E0={e[0]:.6f} sigma_E={e.std():.5f} fmax={fmax_of(f[0]):.3f} elements={sorted(set(numbers))}")
    covered = sorted({z for m in molecules.values() for z in m["numbers"]})
    assert covered == [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53], covered

    relaxations = {}
    for name, (source, sigma, seed) in RELAXATIONS.items():
        mol = molecules[source]
        numbers, charge = mol["numbers"], mol["charge"]
        rng = np.random.default_rng(seed)
        start = (np.array(mol["coords"]) + rng.normal(0.0, sigma, (len(numbers), 3))).astype(np.float32)
        e0, f0, _ = run(calcs[0], numbers, start, charge)
        coords, e, e_nosae, f, q, nfev = relax(calcs[0], saes[0], numbers, start, charge)
        relaxations[name] = {
            "source": source,
            "sigma": sigma,
            "seed": seed,
            "numbers": numbers,
            "charge": charge,
            "initialCoords": tolist(start),
            "initialEnergy": e0,
            "initialFmax": fmax_of(f0),
            "relaxedCoords": tolist(coords),
            "relaxedEnergy": e,
            "relaxedEnergyNoSae": e_nosae,
            "relaxedCharges": tolist(q),
            "fmax": fmax_of(f),
            "evaluations": nfev,
        }
        print(f"{name:24s} E {e0:.6f} -> {e:.6f} eV  fmax {fmax_of(f0):.3f} -> {fmax_of(f):.2e} eV/A  ({nfev} evaluations)")

    xs = np.concatenate([np.linspace(-10.0, 10.0, 4001), np.linspace(-1.0, 1.0, 801)])
    oracle = {
        "generator": "scripts/generate_oracle.py",
        "upstream": {"package": "aimnet (isayevlab/aimnetcentral)", "torch": torch.__version__, "models": [p.name for p in paths], "device": "cpu", "dtype": "float32"},
        "std": "population standard deviation over the 4 members (numpy ddof=0)",
        "units": {"energy": "eV", "forces": "eV/angstrom", "charges": "e", "coords": "angstrom"},
        "molecules": molecules,
        "relaxations": relaxations,
        "erf": {"x": xs.tolist(), "erf": erf(xs).tolist()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(oracle) + "\n")
    print(f"wrote {args.out} ({args.out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
