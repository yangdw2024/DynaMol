import { spawn, spawnSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import https from 'node:https';
import os from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';

export const VERSION = '1.21.0';
const REPO = 'yangdw2024/DynaMol';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function binaryName() {
  return process.platform === 'win32' ? 'dynamol.exe' : 'dynamol';
}

function hasLocalNvidiaGpu() {
  const pref = (process.env.DYNAMOL_VARIANT || process.env.DYNAMOL_ACCEL || 'auto').trim().toLowerCase();
  if (pref === 'cpu') return false;
  if (pref === 'cuda') return true;
  if (!['win32', 'linux'].includes(process.platform) || process.arch !== 'x64') return false;
  try {
    const res = spawnSync('nvidia-smi', ['-L'], { stdio: 'ignore', timeout: 3000 });
    return res.status === 0;
  } catch {
    return false;
  }
}

function platformAssetCandidates() {
  const key = `${process.platform}-${process.arch}`;
  const wantCuda = hasLocalNvidiaGpu();
  if (key === 'win32-x64') {
    return wantCuda
      ? ['dynamol-windows-x86_64-cuda.zip', 'dynamol-windows-x86_64-cpu.zip']
      : ['dynamol-windows-x86_64-cpu.zip'];
  }
  if (key === 'linux-x64') {
    return wantCuda
      ? ['dynamol-linux-x86_64-cuda.tar.gz', 'dynamol-linux-x86_64-cpu.tar.gz']
      : ['dynamol-linux-x86_64-cpu.tar.gz'];
  }
  if (key === 'darwin-arm64') return ['dynamol-macos-arm64-cpu.tar.gz'];
  if (key === 'darwin-x64') return ['dynamol-macos-x86_64-cpu.tar.gz'];
  return [];
}

function defaultCacheDir() {
  if (process.env.DYNAMOL_CACHE_DIR?.trim()) {
    return path.resolve(process.env.DYNAMOL_CACHE_DIR.trim());
  }
  const cacheBase =
    process.platform === 'win32'
      ? process.env.LOCALAPPDATA || path.join(os.homedir(), 'AppData', 'Local')
      : process.env.XDG_CACHE_HOME || path.join(os.homedir(), '.cache');
  return path.join(cacheBase, 'DynaMol', `v${VERSION}`);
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

  const rawExplicit = (process.env.DYNAMOL_BIN || process.env.DYNAMOL_BINARY || '').trim();
  if (rawExplicit) {
    const explicit = path.resolve(rawExplicit);
    return isRunnableFile(explicit) ? explicit : null;
  }

  const localCandidates = [
    path.resolve(__dirname, 'bin', exe),
    path.resolve(__dirname, '..', '.cache', 'cargo_target', 'release', exe),
    path.resolve(__dirname, '..', 'target', 'release', exe),
    path.join(defaultCacheDir(), exe),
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

function httpsGetBuffer(url, redirectsLeft = 5) {
  return new Promise((resolve, reject) => {
    const req = https.get(
      url,
      { headers: { 'User-Agent': `dynamol-npm/${VERSION}` }, timeout: 30000 },
      (res) => {
        if ([301, 302, 303, 307, 308].includes(res.statusCode) && res.headers.location) {
          res.resume();
          if (redirectsLeft <= 0) {
            reject(new Error('Too many redirects'));
            return;
          }
          const next = new URL(res.headers.location, url).toString();
          if (!next.startsWith('https://')) {
            reject(new Error('Refusing non-HTTPS redirect'));
            return;
          }
          resolve(httpsGetBuffer(next, redirectsLeft - 1));
          return;
        }
        if (res.statusCode !== 200) {
          res.resume();
          reject(new Error(`HTTP ${res.statusCode} for ${url}`));
          return;
        }
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => resolve(Buffer.concat(chunks)));
      }
    );
    req.on('timeout', () => req.destroy(new Error(`Timeout downloading ${url}`)));
    req.on('error', reject);
  });
}

function parseSha256Sums(text, targetAsset) {
  for (const raw of text.split(/\r?\n/)) {
    const m = raw.trim().match(/^([0-9a-fA-F]{64})\s+\*?(.+)$/);
    if (m && path.basename(m[2].trim()) === targetAsset) {
      return m[1].toLowerCase();
    }
  }
  return null;
}

export async function ensureBinary() {
  const existing = findBinary();
  if (existing) return existing;

  const candidates = platformAssetCandidates();
  if (candidates.length === 0) {
    throw new Error(
      `No prebuilt DynaMol archive for ${process.platform}-${process.arch}. Build from source with \`cargo install dynamol-cli\` or set DYNAMOL_BIN.`
    );
  }

  const baseUrl = `https://github.com/${REPO}/releases/download/v${VERSION}`;
  const sumsText = (await httpsGetBuffer(`${baseUrl}/SHA256SUMS.txt`)).toString('utf8');
  const cacheDir = defaultCacheDir();
  fs.mkdirSync(cacheDir, { recursive: true });
  const exePath = path.join(cacheDir, binaryName());

  let lastErr = null;
  for (const asset of candidates) {
    const expectedSha = parseSha256Sums(sumsText, asset);
    if (!expectedSha) {
      continue;
    }
    try {
      process.stderr.write(`[DynaMol] Downloading v${VERSION} (${asset}) from GitHub Releases...\n`);
      const archiveBuf = await httpsGetBuffer(`${baseUrl}/${asset}`);
      const actualSha = crypto.createHash('sha256').update(archiveBuf).digest('hex').toLowerCase();
      if (actualSha !== expectedSha) {
        throw new Error(`SHA-256 mismatch for ${asset}: expected ${expectedSha}, got ${actualSha}`);
      }
      const tmpArchive = path.join(cacheDir, asset);
      fs.writeFileSync(tmpArchive, archiveBuf);
      try {
        let extractRes;
        if (asset.endsWith('.zip')) {
          const escapedZip = tmpArchive.replace(/'/g, "''");
          const escapedDst = cacheDir.replace(/'/g, "''");
          extractRes = spawnSync(
            'powershell',
            ['-NoProfile', '-Command', `Expand-Archive -LiteralPath '${escapedZip}' -DestinationPath '${escapedDst}' -Force`],
            { stdio: 'inherit' }
          );
        } else {
          extractRes = spawnSync('tar', ['-xzf', tmpArchive, '-C', cacheDir], { stdio: 'inherit' });
        }
        if (extractRes.status !== 0 || !fs.existsSync(exePath)) {
          throw new Error(`Failed to extract ${asset}`);
        }
        if (process.platform !== 'win32') {
          fs.chmodSync(exePath, 0o755);
        }
        const probe = spawnSync(exePath, ['--version'], { stdio: 'ignore', timeout: 5000 });
        if (probe.status !== 0) {
          fs.unlinkSync(exePath);
          try {
            fs.rmSync(path.join(cacheDir, 'lib'), { recursive: true, force: true });
            for (const entry of fs.readdirSync(cacheDir)) {
              if (entry.endsWith('.dll')) {
                fs.rmSync(path.join(cacheDir, entry), { force: true });
              }
            }
          } catch {
            // ignore cleanup errors
          }
          process.stderr.write(`[DynaMol] Runtime probe failed for ${asset}; falling back to multi-core CPU binary.\n`);
          throw new Error(`Runtime probe failed for ${asset}; falling back to CPU binary`);
        }
        process.stderr.write(`[DynaMol] Verified SHA-256 and cached native binary (${asset}) at ${exePath}\n`);
        return exePath;
      } finally {
        try {
          fs.unlinkSync(tmpArchive);
        } catch {
          // ignore cleanup error
        }
      }
    } catch (err) {
      lastErr = err;
    }
  }

  throw lastErr || new Error(`No matching checksum entry for ${candidates.join(', ')} in v${VERSION} SHA256SUMS.txt`);
}

export function isInstalled() {
  return findBinary() !== null;
}

export function runDynamol(args = [], options = {}) {
  const binPath = findBinary();
  if (!binPath) {
    throw new Error(
      `Native DynaMol binary (${binaryName()}) was not found. Call await ensureBinary(), run \`npx @yangdw2024/dynamol\`, or set DYNAMOL_BIN.`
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
  ensureBinary,
  isInstalled,
  runDynamol,
};
