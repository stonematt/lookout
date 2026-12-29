import { fileURLToPath } from "node:url";

import { defineConfig } from "vitest/config";

import { cleanPathPages } from "./server/clean-paths.js";
import { goldenReadFunctions } from "./server/dev-fixtures.js";
import { releaseDefine } from "./server/release.js";

export default defineConfig({
  plugins: [cleanPathPages(), goldenReadFunctions()],
  // The release version (`../VERSION`) and short SHA, baked into the page
  // (`src/release.ts`). Throws, failing the build, when VERSION is unreadable.
  define: releaseDefine(process.env),
  server: {
    // The lane server: `npm run dev -- --port <port>`.
    strictPort: true,
  },
  build: {
    outDir: "dist",
    target: "es2022",
    rollupOptions: {
      // The site, the debug page that dumps one station's raw /current, and the
      // privacy policy.
      input: {
        main: fileURLToPath(new URL("./index.html", import.meta.url)),
        debug: fileURLToPath(new URL("./debug.html", import.meta.url)),
        privacy: fileURLToPath(new URL("./privacy.html", import.meta.url)),
      },
    },
  },
  test: {
    environment: "node",
    include: ["tests/**/*.test.ts"],
    setupFiles: ["tests/setup.ts"],
  },
});
