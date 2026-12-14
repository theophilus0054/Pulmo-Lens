import { copyFileSync, existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const rootDir = dirname(dirname(fileURLToPath(import.meta.url)));
const srcDir = join(rootDir, "node_modules", "onnxruntime-web", "dist");
const destDir = join(rootDir, "public", "ort");

const files = [
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
];

mkdirSync(destDir, { recursive: true });

for (const file of files) {
  const from = join(srcDir, file);
  const to = join(destDir, file);
  if (existsSync(from)) {
    copyFileSync(from, to);
  }
}
