// Headless runner for tpu.wasm (the simulator inside tpu.html), using node's built-in WASI.
// Usage: node tpu.mjs run path/to/program.tpu [--logs | --orders N]
//        node tpu.mjs check path/to/program.tpu
// Only the program's own directory is visible to the wasm module (read-only use).
import { readFileSync } from "node:fs";
import { dirname, basename, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { WASI } from "node:wasi";

const here = dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const i = args.findIndex((a) => a.endsWith(".tpu"));
let dir = process.cwd();
if (i >= 0) {
  dir = dirname(resolve(args[i]));
  args[i] = basename(args[i]);
}
const wasi = new WASI({ version: "preview1", args: ["tpu", ...args], preopens: { ".": dir }, returnOnExit: true });
const mod = await WebAssembly.compile(readFileSync(resolve(here, "tpu.wasm")));
const inst = await WebAssembly.instantiate(mod, wasi.getImportObject());
process.exitCode = wasi.start(inst);
