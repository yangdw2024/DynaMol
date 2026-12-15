import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';

export const VERSION = '1.16.0';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function binaryName() {
  return process.platform === 'win32' ? 'dynamol.exe' : 'dynamol';
}

function isRunnableFile(filePath) {
  try {
    if (!filePath) return false;
    const stat = fs.statSync(filePath);
    if (!stat.isFile()) return false;
    if (process.platform !== 'win32') {
      fs.accessSync(filePath, fs.constants.X_OK);
    }
    return true;
  } catch {
    return false;
  }
}

export function findBinary() {
  const exe = binaryName();

  const rawExplicit = process.env.DYNAMOL_BIN?.trim();
  if (rawExplicit) {
    const explicit = path.resolve(rawExplicit);
    return isRunnableFile(explicit) ? explicit : null;
  }

  const cacheBase =
    process.platform === 'win32'
      ? process.env.LOCALAPPDATA || path.join(os.homedir(), 'AppData', 'Local')
      : process.env.XDG_CACHE_HOME || path.join(os.homedir(), '.cache');

  const localCandidates = [
    path.resolve(__dirname, 'bin', exe),
    path.resolve(__dirname, '..', '.cache', 'cargo_target', 'release', exe),
    path.resolve(__dirname, '..', 'target', 'release', exe),
    path.join(cacheBase, 'DynaMol', `v${VERSION}`, exe),
  ];
  for (const candidate of localCandidates) {
    if (isRunnableFile(candidate)) {
      return candidate;
    }
  }

  const pathEnv = process.env.PATH || '';
  for (const dir of pathEnv.split(path.delimiter)) {
    if (!dir) continue;
    const candidate = path.join(dir, exe);
    if (isRunnableFile(candidate)) {
      return candidate;
    }
  }

  return null;
}

export function isInstalled() {
  return findBinary() !== null;
}

export function runDynamol(args = [], options = {}) {
  const binPath = findBinary();
  if (!binPath) {
    throw new Error(
      `Native DynaMol binary (${binaryName()}) was not found. Install via \`pip install dynamol && dynamol --download-only\`, \`cargo install dynamol-cli\`, or set DYNAMOL_BIN.`
    );
  }
  return spawn(binPath, args, {
    stdio: 'inherit',
    ...options,
  });
}

export default {
  VERSION,
  findBinary,
  isInstalled,
  runDynamol,
};
