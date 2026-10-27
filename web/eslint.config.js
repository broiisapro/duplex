// @ts-check
import eslint from "@eslint/js";
import tseslint from "typescript-eslint";

export default tseslint.config(
  {
    ignores: ["dist", "dist-pages", "node_modules", "playwright-report", "test-results", "src/gen"],
  },
  eslint.configs.recommended,
  tseslint.configs.recommended,
);
