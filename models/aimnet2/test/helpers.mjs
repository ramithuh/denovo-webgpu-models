/** Shared helpers for the Node test suites. */
import { readFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { loadWeights } from "../src/index.js";

export const ROOT = fileURLToPath(new URL("../", import.meta.url));
export const WEIGHTS_DIR = process.env.AIMNET2_WEIGHTS ?? `${ROOT}weights`;

/** Parity gates vs upstream PyTorch (see README "Parity"). */
export const TOL = Object.freeze({
  energy: (n) => Math.max(1e-5, 2e-7 * n), // eV
  forces: 1e-4, // eV/angstrom, max abs component
  charges: 1e-5, // e
  memberEnergy: 5e-5, // eV, members 1-3 individually (informational; limited by upstream float32 sums)
  energyStd: 1e-5, // eV
  forcesStd: 1e-4, // eV/angstrom
  chargesStd: 1e-5, // e
  relaxedEnergy: 1e-4, // eV
  relaxedRmsd: 0.01, // angstrom, heavy atoms after Kabsch superposition
  fmax: 0.01, // eV/angstrom
});

export async function loadOracle() {
  return JSON.parse(await readFile(`${ROOT}test/fixtures/oracle.json`, "utf8"));
}

/** `fetchShard` callback backed by the local weights directory. */
export function fsFetchShard(dir = WEIGHTS_DIR) {
  return async (filename) => {
    const path = `${dir}/${filename}`;
    if (!existsSync(path)) {
      throw new Error(`${path} not found. Export the weights first: python scripts/export_aimnet2.py (see README).`);
    }
    return new Uint8Array(await readFile(path));
  };
}

export function loadLocalWeights(options = {}) {
  return loadWeights({ fetchShard: fsFetchShard(), ...options });
}

export function maxAbsDiff(a, b) {
  if (a.length !== b.length) throw new Error(`length mismatch ${a.length} vs ${b.length}`);
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

/** Largest eigenvalue of a symmetric matrix (cyclic Jacobi rotations). */
function largestEigenvalue(M) {
  const n = M.length;
  const a = M.map((row) => row.slice());
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off < 1e-30) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p][q]) < 1e-300) continue;
        const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k][p];
          const akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p][k];
          const aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
      }
    }
  }
  return Math.max(...a.map((row, i) => row[i]));
}

/**
 * RMSD (angstrom) between two conformations after optimal rigid superposition (Kabsch, via
 * Horn's quaternion formulation), over the atoms selected by `mask` (default: heavy atoms).
 * `a` and `b` are flat 3N arrays or N x 3 arrays.
 */
export function kabschRmsd(a, b, numbers, mask = (z) => z > 1) {
  const A = typeof a[0] === "number" ? Array.from(a) : a.flat();
  const B = typeof b[0] === "number" ? Array.from(b) : b.flat();
  const idx = numbers.map((z, i) => (mask(z) ? i : -1)).filter((i) => i >= 0);
  const n = idx.length;
  if (n === 0) throw new Error("kabschRmsd: no atoms selected");
  const ca = [0, 0, 0];
  const cb = [0, 0, 0];
  for (const i of idx) for (let c = 0; c < 3; c++) ((ca[c] += A[3 * i + c] / n), (cb[c] += B[3 * i + c] / n));
  const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  let ga = 0;
  let gb = 0;
  for (const i of idx) {
    const p = [0, 1, 2].map((c) => A[3 * i + c] - ca[c]);
    const q = [0, 1, 2].map((c) => B[3 * i + c] - cb[c]);
    for (let r = 0; r < 3; r++) {
      ga += p[r] * p[r];
      gb += q[r] * q[r];
      for (let c = 0; c < 3; c++) S[r][c] += p[r] * q[c];
    }
  }
  const [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = S;
  const K = [
    [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
    [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
    [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
    [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
  ];
  return Math.sqrt(Math.max(0, (ga + gb - 2 * largestEigenvalue(K)) / n));
}

/** True when `energies` never increases by more than `slack` from one entry to the next. */
export function isMonotone(energies, slack) {
  for (let k = 1; k < energies.length; k++) if (energies[k] > energies[k - 1] + slack) return false;
  return true;
}
