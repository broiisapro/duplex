import { defineConfig } from "vitest/config";

// CI runs on a single CPU-capped runner (decision K25): do not fan test files
// out across workers there. Local runs keep full parallelism.
const ci = !!process.env.CI;

export default defineConfig({
  test: {
    include: ["src/**/*.test.ts"],
    environment: "node",
    maxWorkers: ci ? 1 : undefined,
    fileParallelism: !ci,
  },
});
