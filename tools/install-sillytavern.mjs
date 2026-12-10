#!/usr/bin/env node
// Copy the SillyTavern extension into a SillyTavern extensions folder (for development; users can
// instead install the repository from its git URL in SillyTavern's extension installer).
//
//   node tools/install-sillytavern.mjs <SillyTavern extensions folder> [--with-models]
//
// e.g. .../SillyTavern/public/scripts/extensions/third-party, or for Docker the folder mounted there.
// --with-models also copies models/*.onnx, so rigging needs no download.
import { cp, mkdir, rm } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const FILES = ['manifest.json', 'st-extension.js', 'st-extension.css', 'index.html', 'autorig-worker.js', 'vendor'];
const [target, ...flags] = process.argv.slice(2);
if (!target) {
  console.error('usage: node tools/install-sillytavern.mjs <extensions folder> [--with-models]');
  process.exit(1);
}
if (!existsSync(target)) {
  console.error(`${target} does not exist`);
  process.exit(1);
}
const dest = join(resolve(target), 'dynamic-avatar');
await rm(dest, { recursive: true, force: true });
await mkdir(dest, { recursive: true });
for (const f of FILES) await cp(join(ROOT, f), join(dest, f), { recursive: true });
if (flags.includes('--with-models')) await cp(join(ROOT, 'models'), join(dest, 'models'), { recursive: true });
console.log(`Installed to ${dest}. Reload SillyTavern to load it.`);
