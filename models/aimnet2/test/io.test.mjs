import assert from "node:assert/strict";
import test from "node:test";
import { parsePDBLigand, parseSDF, parseSDFAll, parseXYZ, validateExplicitHydrogens, writePDB, writeSDF, writeXYZ } from "../src/io.js";
import { loadOracle, maxAbsDiff } from "./helpers.mjs";

const oracle = await loadOracle();

test("parseSDF reads every oracle MOL block (atoms, coordinates, total charge)", () => {
  for (const [name, ref] of Object.entries(oracle.molecules)) {
    const mol = parseSDF(ref.molblock);
    assert.deepEqual(mol.numbers, ref.numbers, name);
    assert.equal(mol.charge, ref.charge, `${name}: total charge`);
    assert.ok(maxAbsDiff(mol.coords, ref.coords.flat()) < 5.1e-5, `${name}: coordinates`);
    assert.ok(mol.bonds.length > 0, name);
    assert.equal(validateExplicitHydrogens(mol).ok, true, `${name}: ${validateExplicitHydrogens(mol).warnings.join(" ")}`);
  }
});

const ATOM = (x, sym, code = 0) => `${x.toFixed(4).padStart(10)}    0.0000    0.0000 ${sym.padEnd(3)} 0${String(code).padStart(3)}  0  0  0  0  0  0  0  0  0  0`;
const molBlock = (atoms, bonds, props = []) => ["title", "  test", "", `${String(atoms.length).padStart(3)}${String(bonds.length).padStart(3)}  0  0  0  0  0  0  0  0999 V2000`, ...atoms, ...bonds, ...props, "M  END", ""].join("\n");

test("parseSDF: formal charges from M  CHG lines", () => {
  const mol = parseSDF(molBlock([ATOM(0, "N"), ATOM(1.5, "O"), ATOM(3, "C")], ["  1  2  1  0", "  2  3  1  0"], ["M  CHG  2   1   1   2  -1"]));
  assert.deepEqual(mol.formalCharges, [1, -1, 0]);
  assert.equal(mol.charge, 0);
  const cation = parseSDF(molBlock([ATOM(0, "N"), ATOM(1.5, "C")], ["  1  2  1  0"], ["M  CHG  1   1   1"]));
  assert.equal(cation.charge, 1);
});

test("parseSDF: formal charges from the atom block when there is no M  CHG", () => {
  // charge codes: 3 -> +1, 5 -> -1, 2 -> +2, 6 -> -2
  const mol = parseSDF(molBlock([ATOM(0, "N", 3), ATOM(1.5, "O", 5), ATOM(3, "S", 6), ATOM(4.5, "C")], []));
  assert.deepEqual(mol.formalCharges, [1, -1, -2, 0]);
  assert.equal(mol.charge, -2);
});

test("parseSDF: M  CHG supersedes the atom block", () => {
  const mol = parseSDF(molBlock([ATOM(0, "N", 3), ATOM(1.5, "O", 5)], ["  1  2  1  0"], ["M  CHG  1   2  -1"]));
  assert.deepEqual(mol.formalCharges, [0, -1]);
  assert.equal(mol.charge, -1);
});

test("parseSDF: data items, multiple records and loud failures", () => {
  const one = `${molBlock([ATOM(0, "C")], [])}>  <ID>\nabc\n\n>  <NOTE>\nline 1\nline 2\n\n$$$$\n`;
  const two = one + `${molBlock([ATOM(0, "O"), ATOM(1, "H")], ["  1  2  1  0"])}$$$$\n`;
  const mols = parseSDFAll(two);
  assert.equal(mols.length, 2);
  assert.deepEqual(mols[0].properties, { ID: "abc", NOTE: "line 1\nline 2" });
  assert.deepEqual(mols[1].numbers, [8, 1]);
  assert.equal(parseSDF(two.replace(/\n/g, "\r\n")).properties.ID, "abc");
  assert.throws(() => parseSDF(""), /no molecule/);
  assert.throws(() => parseSDF("t\n\n\n  0  0  0     0  0            999 V3000\nM  END\n"), /V3000/);
  assert.throws(() => parseSDF(molBlock([ATOM(0, "R#")], [])), /unsupported atom symbol/);
  assert.throws(() => parseSDF(molBlock([ATOM(0, "C")], ["  1  5  1  0"])), /invalid bond/);
  assert.throws(() => parseSDF("t\n\n\n  3  0  0  0  0  0  0  0  0  0999 V2000\n" + ATOM(0, "C") + "\n"), /ends before/);
});

test("writeSDF round trip keeps atoms, bonds, charges and properties", () => {
  for (const [name, ref] of Object.entries(oracle.molecules)) {
    const mol = parseSDF(ref.molblock);
    const back = parseSDF(writeSDF(mol, { properties: { ENERGY: "-1.5" } }));
    assert.deepEqual(back.numbers, mol.numbers, name);
    assert.deepEqual(back.bonds, mol.bonds, name);
    assert.deepEqual(back.formalCharges, mol.formalCharges, name);
    assert.equal(back.charge, ref.charge, name);
    assert.equal(back.properties.ENERGY, "-1.5");
    assert.ok(maxAbsDiff(back.coords, mol.coords) < 1e-9, name);
  }
  const text = writeSDF(parseSDF(oracle.molecules.pyridinium.molblock));
  assert.match(text, /^M {2}CHG {2}1 {3}4 {3}1$/m);
  assert.ok(text.endsWith("$$$$\n"));
});

test("writeSDF carries a total charge that is not on atoms (XYZ input)", () => {
  const mol = parseXYZ("2\ncharge=-1\nO 0 0 0\nH 0 0 0.97\n");
  const text = writeSDF(mol);
  assert.match(text, /<TOTAL_CHARGE>\n-1\n/);
  assert.equal(parseSDF(text).charge, -1);
});

test("parseXYZ / writeXYZ round trip with charge=", () => {
  const ref = oracle.molecules.acetate;
  const text = writeXYZ({ numbers: ref.numbers, coords: ref.coords, charge: ref.charge, title: "acetate" });
  assert.match(text.split("\n")[1], /^acetate charge=-1$/);
  const mol = parseXYZ(text);
  assert.deepEqual(mol.numbers, ref.numbers);
  assert.equal(mol.charge, -1);
  assert.ok(maxAbsDiff(mol.coords, ref.coords.flat()) < 1e-8);
  assert.equal(parseXYZ("1\n\nC 0 0 0\n").charge, 0);
  assert.equal(parseXYZ("1\nfoo Charge = +2 bar\nC 0 0 0\n").charge, 2);
  assert.deepEqual(parseXYZ("2\n\n8 0 0 0\ncl 0 0 1.7\n").numbers, [8, 17]);
  assert.throws(() => parseXYZ("3\n\nC 0 0 0\n"), /expected 3 atom lines/);
  assert.throws(() => parseXYZ("1\n\nC 0 0 abc\n"), /bad coordinates/);
  assert.throws(() => parseXYZ("1\n\nQq 0 0 0\n"), /Unknown element/);
  assert.throws(() => parseXYZ("hello\n"), /atom count/);
});

const PDB = [
  "HEADER    TEST",
  "ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00 10.00           N  ",
  "HETATM    2  C1  LIG A 301       1.000   2.000   3.000  1.00 20.50           C  ",
  "HETATM    3  O1  LIG A 301       2.200   2.000   3.000  1.00 21.00           O1-",
  "HETATM    4 CL1  LIG A 301       0.100   3.500   3.000  1.00 22.00          CL  ",
  "HETATM    5  H1  LIG A 301       0.400   1.100   3.000  1.00  0.00           H  ",
  "HETATM    6  O   HOH A 401       9.000   9.000   9.000  1.00 30.00           O  ",
  "CONECT    2    3    3    4    5",
  "CONECT    3    2    2",
  "CONECT    4    2",
  "CONECT    5    2",
  "END",
].join("\n");

test("parsePDBLigand extracts the HETATM ligand, skipping protein and water", () => {
  const mol = parsePDBLigand(PDB);
  assert.deepEqual(mol.numbers, [6, 8, 17, 1]);
  assert.deepEqual(mol.atomNames, ["C1", "O1", "CL1", "H1"]);
  assert.deepEqual(Array.from(mol.coords.slice(0, 3)), [1, 2, 3]);
  assert.deepEqual(mol.bfactors, [20.5, 21, 22, 0]);
  assert.deepEqual(mol.formalCharges, [0, -1, 0, 0]);
  assert.equal(mol.charge, -1);
  assert.equal(mol.resName, "LIG");
  assert.deepEqual(mol.bonds, [{ a: 0, b: 1, order: 2 }, { a: 0, b: 2, order: 1 }, { a: 0, b: 3, order: 1 }]);
});

test("parsePDBLigand: element from atom names, residue selection, loud failures", () => {
  const noElement = PDB.split("\n").map((l) => (l.startsWith("HETATM") ? l.slice(0, 66) : l)).join("\n");
  assert.deepEqual(parsePDBLigand(noElement).numbers, [6, 8, 17, 1]);
  const twoLigands = `${PDB.replace("END", "")}HETATM    7 BR1  XYZ B 302       5.000   5.000   5.000  1.00  0.00          BR  \nEND\n`;
  assert.throws(() => parsePDBLigand(twoLigands), /2 ligand residues match \(LIG:A:301, XYZ:B:302\)/);
  assert.deepEqual(parsePDBLigand(twoLigands, { resName: "XYZ" }).numbers, [35]);
  assert.deepEqual(parsePDBLigand(twoLigands, { chainId: "A" }).numbers, [6, 8, 17, 1]);
  assert.throws(() => parsePDBLigand("ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00 10.00           N  \n"), /no HETATM ligand/);
  assert.deepEqual(parsePDBLigand(PDB, { resName: "ALA", includeAtom: true }).numbers, [7]);
});

test("writePDB paints B-factors and round-trips through parsePDBLigand", () => {
  const ref = oracle.molecules.halo_aryl;
  const mol = parseSDF(ref.molblock);
  const text = writePDB(mol, { bfactors: ref.member0.charges, resName: "HAL" });
  const rows = text.split("\n").filter((l) => l.startsWith("HETATM"));
  assert.equal(rows.length, ref.numbers.length);
  for (const [i, row] of rows.entries()) {
    assert.equal(row.length, 80);
    assert.equal(Number(row.slice(60, 66)), Number(ref.member0.charges[i].toFixed(2)));
    assert.equal(row.slice(17, 20), "HAL");
  }
  const back = parsePDBLigand(text);
  assert.deepEqual(back.numbers, mol.numbers);
  assert.ok(maxAbsDiff(back.coords, mol.coords) < 5.1e-4);
  assert.ok(maxAbsDiff(back.bfactors, ref.member0.charges) < 5.1e-3);
  const key = (b) => `${Math.min(b.a, b.b)}-${Math.max(b.a, b.b)}:${b.order}`;
  assert.deepEqual(back.bonds.map(key).sort(), mol.bonds.map(key).sort());
  assert.throws(() => writePDB(mol, { bfactors: [1, 2] }), /bfactors has 2 values/);
  assert.throws(() => writePDB(mol, { resName: "TOOLONG" }), /1-3 characters/);
  // formal charges survive
  const ion = parsePDBLigand(writePDB(parseSDF(oracle.molecules.pyridinium.molblock)));
  assert.equal(ion.charge, 1);
});

test("validateExplicitHydrogens flags hydrogen-stripped structures", () => {
  const aspirin = parseSDF(oracle.molecules.aspirin.molblock);
  assert.equal(validateExplicitHydrogens(aspirin).ok, true);

  // strip the hydrogens (and their bonds), as a heavy-atom-only SDF would be
  const keep = aspirin.numbers.map((z, i) => (z > 1 ? i : -1)).filter((i) => i >= 0);
  const remap = new Map(keep.map((i, k) => [i, k]));
  const stripped = {
    numbers: keep.map((i) => aspirin.numbers[i]),
    coords: keep.flatMap((i) => Array.from(aspirin.coords.slice(3 * i, 3 * i + 3))),
    formalCharges: keep.map(() => 0),
    bonds: aspirin.bonds.filter((b) => remap.has(b.a) && remap.has(b.b)).map((b) => ({ a: remap.get(b.a), b: remap.get(b.b), order: b.order })),
  };
  const report = validateExplicitHydrogens(stripped);
  assert.equal(report.ok, false);
  assert.equal(report.hydrogenCount, 0);
  assert.equal(report.missing.reduce((s, m) => s + m.deficit, 0), 8); // aspirin is C9H8O4
  assert.match(report.warnings.join(" "), /8 hydrogen\(s\) appear to be missing/);

  // one missing hydrogen is caught through the valence check
  const h = aspirin.numbers.lastIndexOf(1);
  const oneShort = { ...aspirin, numbers: aspirin.numbers.filter((_, i) => i !== h), bonds: aspirin.bonds.filter((b) => b.a !== h && b.b !== h).map((b) => ({ a: b.a - (b.a > h), b: b.b - (b.b > h), order: b.order })), formalCharges: aspirin.formalCharges.filter((_, i) => i !== h) };
  const short = validateExplicitHydrogens(oneShort);
  assert.equal(short.ok, false);
  assert.equal(short.missing.length, 1);
  assert.equal(short.missing[0].deficit, 1);

  // no bonds (XYZ): only the "no hydrogens at all" rule applies
  assert.equal(validateExplicitHydrogens(parseXYZ("2\n\nC 0 0 0\nO 0 0 1.2\n")).ok, false);
  assert.equal(validateExplicitHydrogens(parseXYZ("3\n\nO 0 0 0\nH 0 0 1\nH 0 1 0\n")).ok, true);
  // with bonds, genuinely hydrogen-free molecules pass
  const ccl4 = parseSDF(molBlock([ATOM(0, "C"), ATOM(1, "Cl"), ATOM(2, "Cl"), ATOM(3, "Cl"), ATOM(4, "Cl")], ["  1  2  1  0", "  1  3  1  0", "  1  4  1  0", "  1  5  1  0"]));
  assert.equal(validateExplicitHydrogens(ccl4).ok, true);
});
