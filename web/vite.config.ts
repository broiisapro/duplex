import { fileURLToPath } from "node:url";

import { defineConfig } from "vite";

import { resolveWebPort } from "./src/ports.ts";

// The dev server and the preview server share the web port from the
// DUPLEX_PORT_BASE scheme (see src/ports.ts).
const webPort = resolveWebPort(process.env.DUPLEX_PORT_BASE);

export default defineConfig({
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
  build: {
    // Two entries: the session UI (index.html) and the standalone trace
    // explorer (trace.html), which runs with no backend.
    rolldownOptions: {
      input: {
        main: fileURLToPath(new URL("./index.html", import.meta.url)),
        trace: fileURLToPath(new URL("./trace.html", import.meta.url)),
      },
    },
  },
});
