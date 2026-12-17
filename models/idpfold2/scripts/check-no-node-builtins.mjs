#!/usr/bin/env node
// Enforces the pure-ESM rule for src/: code there must run unchanged in a browser.
//
//   node scripts/check-no-node-builtins.mjs [dir ...]      (default: src)
//
// Flags `node:` specifiers, imports of bare Node built-ins (fs, path, crypto, ...),
// `require(`, `process.`, `Buffer`, `__dirname` and `__filename`. Comments are ignored,
// and string contents are only inspected as module specifiers, so WGSL kept in template
// strings can say "buffer" freely. Exits 1 on any violation.

import { readdir, readFile } from 'node:fs/promises';
import { builtinModules } from 'node:module';
import { join, relative, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const REPO_ROOT = resolve(fileURLToPath(import.meta.url), '..', '..');
const BUILTINS = new Set(builtinModules.filter((name) => !name.startsWith('_')));

const SPECIFIER_CONTEXT = /(?:\bfrom|\bimport|\bimport\s*\(|\brequire\s*\()\s*$/;
const CODE_RULES = [
  [/\brequire\s*\(/g, '`require(` (CommonJS)'],
  [/(?<![\w$.])process\s*(?:\.|\[|\?\.)/g, '`process.` (Node global)'],
  [/(?<![\w$.])Buffer\b/g, '`Buffer` (Node global)'],
  [/\bglobalThis\s*\.\s*(?:process|Buffer|require)\b/g, 'Node global reached through globalThis'],
  [/\b__dirname\b/g, '`__dirname`'],
  [/\b__filename\b/g, '`__filename`'],
];
// A `/` after one of these starts a regex literal, not a division.
const REGEX_PREFIX = /(?:^|[(,=:[!&|?{};+\-*%<>~^]|\breturn|\btypeof|\bcase|\bin|\bof|\bvoid)\s*$/;

/**
 * Split source into code (comments and literal contents blanked with spaces, so offsets
 * and line numbers survive) and the list of plain string literals.
 */
export function tokenize(source) {
  const code = source.split('');
  const strings = [];
  const blank = (from, to) => {
    for (let k = from; k < to; k++) if (code[k] !== '\n') code[k] = ' ';
  };
  const templateDepth = []; // brace depth of each open `${ ... }`
  let i = 0;

  const skipTemplateText = () => {
    // `i` is just past a backtick or past the `}` closing an interpolation.
    const start = i;
    while (i < source.length) {
      if (source[i] === '\\') i += 2;
      else if (source[i] === '`') { blank(start, i); i += 1; return; }
      else if (source[i] === '$' && source[i + 1] === '{') {
        blank(start, i); i += 2; templateDepth.push(0); return;
      } else i += 1;
    }
    blank(start, i);
  };

  while (i < source.length) {
    const ch = source[i];
    const next = source[i + 1];
    if (ch === '/' && next === '/') {
      const end = source.indexOf('\n', i);
      const stop = end === -1 ? source.length : end;
      blank(i, stop); i = stop;
    } else if (ch === '/' && next === '*') {
      const end = source.indexOf('*/', i + 2);
      const stop = end === -1 ? source.length : end + 2;
      blank(i, stop); i = stop;
    } else if (ch === '"' || ch === "'") {
      const start = i;
      i += 1;
      while (i < source.length && source[i] !== ch && source[i] !== '\n') i += source[i] === '\\' ? 2 : 1;
      strings.push({ value: source.slice(start + 1, i), index: start });
      blank(start + 1, i);
      i += 1;
    } else if (ch === '`') {
      i += 1;
      skipTemplateText();
    } else if (ch === '{' && templateDepth.length) {
      templateDepth[templateDepth.length - 1] += 1; i += 1;
    } else if (ch === '}' && templateDepth.length) {
      if (templateDepth[templateDepth.length - 1] === 0) {
        templateDepth.pop(); i += 1; skipTemplateText();
      } else { templateDepth[templateDepth.length - 1] -= 1; i += 1; }
    } else if (ch === '/' && REGEX_PREFIX.test(code.slice(Math.max(0, i - 16), i).join(''))) {
      const start = i;
      let inClass = false;
      i += 1;
      while (i < source.length && source[i] !== '\n' && (inClass || source[i] !== '/')) {
        if (source[i] === '\\') i += 1;
        else if (source[i] === '[') inClass = true;
        else if (source[i] === ']') inClass = false;
        i += 1;
      }
      blank(start + 1, i);
      i += 1;
    } else i += 1;
  }
  return { code: code.join(''), strings };
}

const isBuiltinSpecifier = (spec) => BUILTINS.has(spec) || BUILTINS.has(spec.split('/')[0]);

/** Returns [{ line, rule, text }] for one source file. */
export function scanSource(source) {
  const { code, strings } = tokenize(source);
  const lines = source.split('\n');
  const lineOf = (index) => code.slice(0, index).split('\n').length;
  const found = [];
  const report = (index, rule) => {
    const line = lineOf(index);
    found.push({ line, rule, text: lines[line - 1].trim() });
  };

  for (const { value, index } of strings) {
    if (value.startsWith('node:')) report(index, `\`node:\` specifier '${value}'`);
    else if (isBuiltinSpecifier(value) && SPECIFIER_CONTEXT.test(code.slice(Math.max(0, index - 40), index))) {
      report(index, `import of Node built-in '${value}'`);
    }
  }
  for (const [pattern, rule] of CODE_RULES) {
    for (const match of code.matchAll(pattern)) report(match.index, rule);
  }
  return found.sort((a, b) => a.line - b.line);
}

async function* walk(dir) {
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) yield* walk(path);
    else if (/\.(?:js|mjs)$/.test(entry.name)) yield path;
  }
}

/** Scans every .js / .mjs file under `dir`. Returns { files, violations }. */
export async function scanTree(dir) {
  const violations = [];
  let files = 0;
  for await (const path of walk(dir)) {
    files += 1;
    for (const v of scanSource(await readFile(path, 'utf8'))) violations.push({ file: path, ...v });
  }
  return { files, violations };
}

async function main(argv) {
  const dirs = argv.length ? argv.map((d) => resolve(d)) : [join(REPO_ROOT, 'src')];
  let files = 0;
  const violations = [];
  for (const dir of dirs) {
    try {
      const result = await scanTree(dir);
      files += result.files;
      violations.push(...result.violations);
    } catch (err) {
      if (err.code !== 'ENOENT') throw err;
      console.log(`check-no-node-builtins: ${relative(REPO_ROOT, dir) || dir} does not exist yet, nothing to scan`);
    }
  }
  for (const v of violations) {
    console.error(`${relative(REPO_ROOT, v.file)}:${v.line}: ${v.rule}\n    ${v.text}`);
  }
  if (violations.length) {
    console.error(`check-no-node-builtins: ${violations.length} violation(s) in ${files} file(s)`);
    return 1;
  }
  console.log(`check-no-node-builtins: OK, ${files} file(s) scanned, 0 violations`);
  return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = await main(process.argv.slice(2));
}
