import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The page goes into the Python package, so that nobody needs Node to run it.
export default defineConfig({
  plugins: [react()],
  base: "/",
  build: {
    outDir: "../src/stemsight/studio/static",
    emptyOutDir: true,
    assetsInlineLimit: 0, // the page may only load files of its own server, no data: URLs
    modulePreload: { polyfill: false }, // it would be a script inside the page
    sourcemap: false,
    target: "es2023",
  },
  server: { proxy: { "/api": { target: "http://127.0.0.1:8420", ws: true, changeOrigin: true, headers: { origin: "http://127.0.0.1:8420" } } } },
  test: { environment: "node", include: ["tests/**/*.test.ts"] },
});
