import { cp, mkdir, readdir, rm } from 'node:fs/promises';

const runtime = 'node_modules/onnxruntime-web/dist';
await rm('dist', { recursive: true, force: true });
await cp('public', 'dist', { recursive: true });
await mkdir('dist/runtime');
for (const file of await readdir(runtime)) {
  if (file === 'ort.wasm.min.mjs' || /^ort-wasm-simd-threaded\.(mjs|wasm)$/.test(file)) {
    await cp(`${runtime}/${file}`, `dist/runtime/${file}`);
  }
}
