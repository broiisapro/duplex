/**
 * A plain file server for a built static site, so that a spec needs no other
 * process. Used by the specs for `dist-pages/` and `dist-public/`.
 */

import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { extname, join, normalize, sep } from "node:path";

const CONTENT_TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".map": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
};

export interface StaticSite {
  baseURL: string;
  close(): Promise<void>;
}

function safePath(root: string, urlPath: string): string | null {
  const decoded = decodeURIComponent(urlPath.split("?")[0] ?? "/");
  const relative = normalize(decoded).replace(/^([/\\])+/, "");
  const path = join(root, relative === "" || relative === "." ? "index.html" : relative);
  if (path !== root && !path.startsWith(`${root}${sep}`)) return null;
  return path;
}

export async function serveSite(root: string): Promise<StaticSite> {
  const server = createServer((request, response) => {
    const path = safePath(root, request.url ?? "/");
    if (path === null) {
      response.writeHead(403).end("forbidden");
      return;
    }
    readFile(path)
      .then((body) => {
        response.writeHead(200, {
          "content-type": CONTENT_TYPES[extname(path)] ?? "application/octet-stream",
        });
        response.end(body);
      })
      .catch(() => response.writeHead(404).end("missing"));
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  if (address === null || typeof address === "string") {
    throw new Error("the static server did not bind a port");
  }
  return {
    baseURL: `http://127.0.0.1:${address.port}`,
    close: () =>
      new Promise<void>((resolve, reject) =>
        server.close((error) => (error === undefined ? resolve() : reject(error))),
      ),
  };
}
