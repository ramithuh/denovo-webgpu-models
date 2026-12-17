// Minimal demo: sequence -> ESM-2 650M -> IDPFold2 (200 steps) -> C-alpha PDB, all on WebGPU.
// Serve the repository root (npm run serve) and open /demo/.

import { createIDPFold2 } from '../src/index.js';

const WEIGHTS = {
  esm2: new URL('../weights/esm2-650m-int8/', import.meta.url).href,
  idpfold2: new URL('../weights/idpfold2-int8/', import.meta.url).href,
};

const $ = (id) => document.getElementById(id);
const mib = (bytes) => `${(bytes / 2 ** 20).toFixed(0)} MiB`;

let pipeline = null;
let downloadUrl = null;
// ESM-2 is unloaded after each use, so its embeddings are kept: a new seed for a known sequence
// only costs the sampling loop.
const embeddings = new Map();

function setStatus(text, error = false) {
  $('status').textContent = text;
  $('status').classList.toggle('error', error);
}

function onProgress(p) {
  const bar = $('progress');
  if (p.stage === 'weights') {
    bar.value = p.loadedBytes / p.totalBytes;
    setStatus(`Loading ${p.model} weights: ${mib(p.loadedBytes)} of ${mib(p.totalBytes)}${p.fromCache ? ' (cached)' : ''}`);
  } else if (p.stage === 'esm2') {
    bar.removeAttribute('value');
    setStatus('Embedding the sequence with ESM-2');
  } else if (p.stage === 'sampling') {
    bar.value = p.step / p.nsteps;
    setStatus(`Sampling: step ${p.step} of ${p.nsteps}`);
  }
}

function showStats(rows) {
  const table = $('stats');
  table.replaceChildren(...rows.map(([name, value]) => {
    const tr = document.createElement('tr');
    for (const text of [name, value]) tr.appendChild(document.createElement('td')).textContent = text;
    return tr;
  }));
}

// Radius of gyration and consecutive C-alpha distances, in Angstrom. `breaks` holds the first
// residue index of every chain, where there is no bond to the previous residue.
function geometry(coords, breaks) {
  const n = coords.length / 3;
  const mean = [0, 0, 0];
  for (let i = 0; i < coords.length; i += 1) mean[i % 3] += coords[i] / n;
  let rg2 = 0;
  for (let i = 0; i < coords.length; i += 1) rg2 += (coords[i] - mean[i % 3]) ** 2 / n;
  let sum = 0;
  let count = 0;
  for (let i = 1; i < n; i += 1) {
    if (breaks.has(i)) continue;
    sum += Math.hypot(coords[3 * i] - coords[3 * i - 3], coords[3 * i + 1] - coords[3 * i - 2], coords[3 * i + 2] - coords[3 * i - 1]);
    count += 1;
  }
  return { rg: Math.sqrt(rg2), caCa: count ? sum / count : NaN };
}

async function cacheStorage() {
  try {
    return await globalThis.caches?.open('idpfold2-webgpu-weights') ?? null;
  } catch {
    return null; // not a secure context, or storage is disabled
  }
}

async function run() {
  const sequence = $('sequence').value.replace(/\s+/g, '').toUpperCase();
  const seed = Number($('seed').value) || 0;
  $('run').disabled = true;
  try {
    if (!pipeline) {
      setStatus('Starting WebGPU');
      pipeline = await createIDPFold2({ weights: WEIGHTS, cache: await cacheStorage(), onProgress });
    }
    const result = await pipeline.run(sequence, { seed, plmEmb: embeddings.get(sequence) ?? null });
    embeddings.set(sequence, result.plmEmb);
    if (result.nonFinite) throw new Error(`the sampler produced ${result.nonFinite} non-finite values`);

    const breaks = new Set();
    let offset = 0;
    for (const chain of result.seq.chains) {
      breaks.add(offset);
      offset += chain.length;
    }
    const { rg, caCa } = geometry(result.coords, breaks);
    const { info } = pipeline.gpu;
    const t = result.timings;
    showStats([
      ['Residues', `${result.coords.length / 3} in ${result.seq.chains.length} chain(s)`],
      ['Radius of gyration', `${rg.toFixed(2)} Å`],
      ['Mean CA-CA distance', `${caCa.toFixed(2)} Å`],
      ['ESM-2', t.esm2Ms === undefined ? 'embedding reused' : `${t.esm2Ms.toFixed(0)} ms`],
      ['Sampling', `${(t.samplingMs / 1000).toFixed(1)} s (${t.msPerStep.toFixed(1)} ms per step, ${result.steps} steps)`],
      ['Total', `${(t.totalMs / 1000).toFixed(1)} s`],
      ['Peak GPU memory', mib(result.vram.peakBytes)],
      ['GPU', [info.vendor, info.architecture, info.description].filter(Boolean).join(' ') || 'unknown'],
    ]);
    $('pdb').textContent = result.pdb;
    $('pdb').hidden = false;
    if (downloadUrl) URL.revokeObjectURL(downloadUrl);
    downloadUrl = URL.createObjectURL(new Blob([result.pdb], { type: 'chemical/x-pdb' }));
    Object.assign($('download'), { href: downloadUrl, download: `idpfold2_seed${seed}.pdb`, hidden: false });
    $('progress').value = 1;
    setStatus('Done.');
  } catch (err) {
    $('progress').value = 0;
    setStatus(String(err?.message ?? err), true);
  } finally {
    $('run').disabled = false;
  }
}

if (!navigator.gpu) {
  setStatus('WebGPU is not available in this browser.', true);
  $('run').disabled = true;
} else {
  $('run').addEventListener('click', run);
}
