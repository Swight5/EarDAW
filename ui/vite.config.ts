import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import { join, relative, sep } from "node:path";
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import type { Plugin } from "vite";
import { defineConfig } from "vitest/config";

const here = fileURLToPath(new URL(".", import.meta.url));
const read = (file: string) => readFileSync(join(here, file), "utf8").replaceAll("\r\n", "\n");
const hash = (text: string) => createHash("sha256").update(text).digest("hex");

/** What the page was built from, so that a test can tell when somebody forgot to build it again. */
function sources(): string {
  const files = ["index.html", "package-lock.json", "vite.config.ts"];
  for (const folder of ["src", "public"])
    for (const f of readdirSync(join(here, folder), { recursive: true, withFileTypes: true }))
      if (f.isFile() && !f.name.startsWith(".")) files.push(relative(here, join(f.parentPath, f.name)).replaceAll(sep, "/"));
  return hash(files.sort().map((f) => `${f}\n${hash(read(f))}\n`).join(""));
}

/** The license of everything that ends up in the page. */
function licenses(): string {
  const lock = JSON.parse(read("package-lock.json")) as { packages: Record<string, { version: string; license: string; dev?: boolean }> };
  return Object.entries(lock.packages).filter(([path, p]) => path && !p.dev).map(([path, p]) => {
    const name = path.replace("node_modules/", "");
    const text = name === "gsap" ? /\/\*!([^]*?)\*\//.exec(read(`${path}/gsap-core.js`))![1]!.replaceAll(/^ \*\s?/gm, "").trim() : read(`${path}/LICENSE`).trim();
    return `${name} ${p.version}\nLicense: ${p.license}\n\n${text}\n`;
  }).join(`\n${"-".repeat(80)}\n\n`);
}

const papers: Plugin = {
  name: "papers",
  generateBundle() {
    this.emitFile({ type: "asset", fileName: "sources.sha256", source: `${sources()}\n` });
    this.emitFile({ type: "asset", fileName: "licenses.txt", source: `The studio's page contains these works of others. StemSight itself is under the MIT license.\n\n${licenses()}` });
  },
};

// The page goes into the Python package, so that nobody needs Node to run it.
export default defineConfig({
  plugins: [react(), papers],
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
