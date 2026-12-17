#!/usr/bin/env node
// Static file server for the demo and the browser parity harness. Zero dependencies.
//
//   node scripts/serve.mjs [--port 8080] [--host 127.0.0.1]
//
// Serves the repository root (src/, demo/, weights/, test/), so the pages import the library
// straight from src/ with no build step. The harness runner (test/browser/run-chromium.mjs)
// starts the same server in-process and passes `onPost` to receive the page's log lines and
// results as POSTs to /__harness/<name>.

import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import { createServer } from 'node:http';
import { extname, join, normalize, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

export const REPO_ROOT = resolve(fileURLToPath(import.meta.url), '..', '..');

const TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.pdb': 'text/plain; charset=utf-8',
  '.md': 'text/plain; charset=utf-8',
  '.bin': 'application/octet-stream',
};

async function readBody(req) {
  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  return Buffer.concat(chunks).toString('utf8');
}

/**
 * Starts the server. Resolves to { server, port, origin, close() }.
 *
 * @param options.root    directory to serve (default: the repository root)
 * @param options.port    0 picks a free port
 * @param options.onPost  (name, bodyText) for POST /__harness/<name>
 */
export function startServer({ root = REPO_ROOT, port = 0, host = '127.0.0.1', onPost = null } = {}) {
  const base = resolve(root);
  const server = createServer(async (req, res) => {
    try {
      const url = new URL(req.url, 'http://localhost');
      if (req.method === 'POST' && url.pathname.startsWith('/__harness/')) {
        const body = await readBody(req);
        await onPost?.(url.pathname.slice('/__harness/'.length), body);
        res.writeHead(204).end();
        return;
      }
      if (req.method !== 'GET' && req.method !== 'HEAD') {
        res.writeHead(405).end();
        return;
      }
      let path = normalize(join(base, decodeURIComponent(url.pathname)));
      if (path !== base && !path.startsWith(base + sep)) {
        res.writeHead(403).end();
        return;
      }
      let info = await stat(path).catch(() => null);
      if (info?.isDirectory()) {
        path = join(path, 'index.html');
        info = await stat(path).catch(() => null);
      }
      if (!info?.isFile()) {
        res.writeHead(404, { 'content-type': 'text/plain' }).end('not found');
        return;
      }
      res.writeHead(200, {
        'content-type': TYPES[extname(path)] ?? 'application/octet-stream',
        'content-length': info.size,
        'cache-control': 'no-store',
      });
      if (req.method === 'HEAD') res.end();
      else createReadStream(path).pipe(res);
    } catch (err) {
      res.writeHead(500, { 'content-type': 'text/plain' }).end(String(err?.message ?? err));
    }
  });
  return new Promise((done, fail) => {
    server.once('error', fail);
    server.listen(port, host, () => {
      const actual = server.address().port;
      done({
        server,
        port: actual,
        origin: `http://${host}:${actual}`,
        close: () => new Promise((closed) => {
          server.closeAllConnections?.();
          server.close(() => closed());
        }),
      });
    });
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const args = process.argv.slice(2);
  const option = (name, fallback) => {
    const i = args.indexOf(`--${name}`);
    return i === -1 ? fallback : args[i + 1];
  };
  const { origin } = await startServer({ port: Number(option('port', 8080)), host: option('host', '127.0.0.1') });
  console.log(`serving ${REPO_ROOT}\n  demo     ${origin}/demo/\n  harness  ${origin}/test/browser/harness.html`);
}
