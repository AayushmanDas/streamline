import { copyFileSync, existsSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const rootDir = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const srcWasm = resolve(rootDir, 'node_modules/occt-import-js/dist/occt-import-js.wasm');
const destWasm = resolve(rootDir, 'public/wasm/occt-import-js.wasm');

if (existsSync(srcWasm)) {
  mkdirSync(dirname(destWasm), { recursive: true });
  copyFileSync(srcWasm, destWasm);
  console.log(`Copied WASM binary to ${destWasm}`);
} else {
  console.warn(`occt-import-js.wasm not found at ${srcWasm}; skipping copy.`);
}
