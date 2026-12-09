#!/usr/bin/env node

import process from 'node:process';
import { VERSION, findBinary, runDynamol } from '../index.js';

const args = process.argv.slice(2);
const binPath = findBinary();

if (!binPath) {
  if (args.length === 1 && (args[0] === '--version' || args[0] === '-V')) {
    console.log(`dynamol ${VERSION}`);
    process.exit(0);
  }
  const exe = process.platform === 'win32' ? 'dynamol.exe' : 'dynamol';
  console.error(`Error: Native DynaMol binary (${exe}) was not found.`);
  console.error('Set DYNAMOL_BIN to its full path, or install it via:');
  console.error('  pip install dynamol && dynamol --download-only');
  console.error('  cargo install dynamol-cli');
  console.error(`  https://github.com/yangdw2024/DynaMol/releases/tag/v${VERSION}`);
  process.exit(1);
}

const child = runDynamol(args);
child.on('exit', (code, signal) => {
  if (signal) {
    process.kill(process.pid, signal);
  } else {
    process.exit(code ?? 0);
  }
});
