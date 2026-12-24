import { defineConfig } from "vitest/config";

// In CI, run test files one at a time so that a small runner does not time them
// out. Local runs keep full parallelism.
const ci = !!process.env.CI;

export default defineConfig({
  test: {
    include: ["src/**/*.test.ts"],
    environment: "node",
    maxWorkers: ci ? 1 : undefined,
    fileParallelism: !ci,
  },
});
