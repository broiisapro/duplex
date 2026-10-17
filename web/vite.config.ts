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
});
