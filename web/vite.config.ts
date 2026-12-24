import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, renameSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { fileURLToPath } from "node:url";

import { defineConfig, loadEnv, type Plugin, type UserConfig } from "vite";

import { resolveWebPort } from "./src/ports.ts";

// The dev server and the preview server share the web port from the
// DUPLEX_PORT_BASE scheme (see src/ports.ts).
const webPort = resolveWebPort(process.env.DUPLEX_PORT_BASE);

const WEB_ROOT = fileURLToPath(new URL(".", import.meta.url));
const REPO_ROOT = fileURLToPath(new URL("..", import.meta.url));

/** The sample sessions the static build bundles (repo-root fixtures directory). */
const FIXTURE_TRACES_DIR = join(REPO_ROOT, "fixtures", "traces");
/** Traces recorded later (at ship) are dropped here; the build copies both. */
const PUBLIC_TRACES_DIR = join(WEB_ROOT, "public", "traces");
const PAGES_OUT_DIR = join(WEB_ROOT, "dist-pages");
const PUBLIC_OUT_DIR = join(WEB_ROOT, "dist-public");
/** The static site's front page. The app's own index.html is the call page. */
const START_PAGE = join(WEB_ROOT, "pages", "index.html");

interface TraceIndexEntry {
  file: string;
  session_id: string;
  turns: number;
}

function readTraceIndexEntry(path: string): TraceIndexEntry | null {
  try {
    const decoded: unknown = JSON.parse(readFileSync(path, "utf8"));
    if (typeof decoded !== "object" || decoded === null) return null;
    const trace = decoded as Record<string, unknown>;
    const sessionId = trace["session_id"];
    if (typeof sessionId !== "string" || sessionId === "") return null;
    const turns = Array.isArray(trace["turns"]) ? trace["turns"].length : 0;
    return { file: basename(path), session_id: sessionId, turns };
  } catch {
    return null;
  }
}

function traceJsonFiles(dir: string): string[] {
  if (!existsSync(dir)) return [];
  return readdirSync(dir)
    .filter((name) => name.endsWith(".json") && name !== "index.json")
    .sort();
}

/**
 * Build the static trace explorer: `trace.html` plus every bundled trace and
 * an `index.json` the session picker reads. The traces come from
 * `fixtures/traces/` (the sample sessions) and `public/traces/` (recorded
 * sessions dropped in at ship); nothing is fetched from a backend at runtime.
 */
function bundleTraces(siteDir: string): Plugin {
  return {
    name: "duplex-bundle-traces",
    apply: "build",
    closeBundle() {
      const outDir = join(siteDir, "traces");
      mkdirSync(outDir, { recursive: true });
      const sources = [
        ...traceJsonFiles(FIXTURE_TRACES_DIR).map((name) => join(FIXTURE_TRACES_DIR, name)),
        ...traceJsonFiles(PUBLIC_TRACES_DIR).map((name) => join(PUBLIC_TRACES_DIR, name)),
      ];
      const seen = new Set<string>();
      const entries: TraceIndexEntry[] = [];
      for (const source of sources) {
        const file = basename(source);
        if (seen.has(file)) continue;
        const entry = readTraceIndexEntry(source);
        if (entry === null) {
          this.warn(`skipping ${source}: not a trace.v1 JSON file`);
          continue;
        }
        seen.add(file);
        copyFileSync(source, join(outDir, file));
        entries.push(entry);
      }
      entries.sort((a, b) => a.file.localeCompare(b.file));
      writeFileSync(
        join(outDir, "index.json"),
        `${JSON.stringify({ schema_version: "trace-index.v1", traces: entries }, null, 2)}\n`,
      );
    },
  };
}

/** Put the start page at the root of the static site, linking to the explorer. */
function addStartPage(): Plugin {
  return {
    name: "duplex-start-page",
    apply: "build",
    closeBundle() {
      mkdirSync(PAGES_OUT_DIR, { recursive: true });
      copyFileSync(START_PAGE, join(PAGES_OUT_DIR, "index.html"));
    },
  };
}

/** The public demo is served from the root of its site. */
function nameDemoPageIndex(): Plugin {
  return {
    name: "duplex-demo-index",
    apply: "build",
    closeBundle() {
      renameSync(join(PUBLIC_OUT_DIR, "demo.html"), join(PUBLIC_OUT_DIR, "index.html"));
    },
  };
}

/** The public demo can't work without these, so its build refuses to run. */
function requireDemoSettings(mode: string): void {
  const env = loadEnv(mode, WEB_ROOT);
  const missing = ["VITE_DEMO_WORKER_URL", "VITE_TURNSTILE_SITE_KEY"].filter((name) => !env[name]);
  if (missing.length > 0) {
    throw new Error(`the public demo build needs ${missing.join(" and ")}`);
  }
}

/**
 * `vite build` builds the app (index.html + trace.html) for the preview
 * server; `vite build --mode pages` builds the backend-free site (start page and
 * trace explorer) into `dist-pages/` with relative asset URLs, ready for any
 * static host.
 *
 * `vite build --mode public` builds the public demo (the call page and the trace
 * explorer) into `dist-public/`. It needs `VITE_DEMO_WORKER_URL` and
 * `VITE_TURNSTILE_SITE_KEY`; `VITE_DEMO_VIDEO_URL` adds the video.
 */
export default defineConfig(({ mode }): UserConfig => {
  const pages = mode === "pages";
  const demo = mode === "public";
  if (demo) requireDemoSettings(mode);
  return {
    define: {
      // Read by src/trace.ts: without ?src=, offer the bundled session picker.
      __TRACE_PICKER__: JSON.stringify(pages || demo),
    },
    server: {
      host: "127.0.0.1",
      port: webPort,
      strictPort: true,
    },
    preview: {
      host: "127.0.0.1",
      port: webPort,
      strictPort: true,
    },
    plugins: pages
      ? [bundleTraces(PAGES_OUT_DIR), addStartPage()]
      : demo
        ? [bundleTraces(PUBLIC_OUT_DIR), nameDemoPageIndex()]
        : [],
    base: pages || demo ? "./" : "/",
    build: demo
      ? {
          outDir: "dist-public",
          emptyOutDir: true,
          rolldownOptions: {
            input: {
              demo: fileURLToPath(new URL("./demo.html", import.meta.url)),
              trace: fileURLToPath(new URL("./trace.html", import.meta.url)),
            },
          },
        }
      : pages
      ? {
          outDir: "dist-pages",
          emptyOutDir: true,
          rolldownOptions: {
            input: {
              trace: fileURLToPath(new URL("./trace.html", import.meta.url)),
            },
          },
        }
      : {
          // Two entries: the session UI (index.html) and the standalone trace
          // explorer (trace.html), which runs with no backend.
          rolldownOptions: {
            input: {
              main: fileURLToPath(new URL("./index.html", import.meta.url)),
              trace: fileURLToPath(new URL("./trace.html", import.meta.url)),
            },
          },
        },
  };
});
