#!/usr/bin/env node

import { spawn, spawnSync } from 'node:child_process';
import process from 'node:process';
import { VERSION, ensureBinary } from '../index.js';

function findPython() {
  const candidates =
    process.platform === 'win32' ? ['python', 'py', 'python3'] : ['python3', 'python'];
  for (const cmd of candidates) {
    const res = spawnSync(cmd, ['--version'], { stdio: 'ignore' });
    if (res.status === 0) return cmd;
  }
  return null;
}

function runPythonFallback(args) {
  const py = findPython();
  if (!py) {
    console.error(
      `[DynaMol] Could not download prebuilt native binary and Python 3.9+ was not found in PATH.\n` +
        `Download a prebuilt archive from https://github.com/yangdw2024/DynaMol/releases/tag/v${VERSION} or run \`cargo install dynamol-cli\`.`
    );
    process.exit(1);
  }
  const pinnedSpec = `dynamol==${VERSION}`;
  const check = spawnSync(
    py,
    ['-c', `import sys, dynamol; sys.exit(0 if getattr(dynamol, "__version__", "") == "${VERSION}" else 1)`],
    { stdio: 'ignore' }
  );
  if (check.status !== 0) {
    const isVenv =
      spawnSync(py, ['-c', 'import sys; sys.exit(0 if sys.prefix != sys.base_prefix else 1)'], {
        stdio: 'ignore',
      }).status === 0;
    const isExternallyManaged =
      !isVenv &&
      spawnSync(
        py,
        [
          '-c',
          "import pathlib, sysconfig, sys; p = pathlib.Path(sysconfig.get_path('stdlib')) / 'EXTERNALLY-MANAGED'; sys.exit(0 if p.exists() else 1)",
        ],
        { stdio: 'ignore' }
      ).status === 0;

    if (isExternallyManaged) {
      const hasPipx = spawnSync('pipx', ['--version'], { stdio: 'ignore' }).status === 0;
      if (hasPipx) {
        const res = spawnSync('pipx', ['run', pinnedSpec, ...args], { stdio: 'inherit' });
        process.exit(res.status ?? 0);
      }
      console.error(
        `[DynaMol] Externally-managed Python detected (PEP 668). Install cleanly via:\n` +
          `  pipx install ${pinnedSpec}\n` +
          `  uv tool install ${pinnedSpec}`
      );
      process.exit(1);
    }

    const install = spawnSync(
      py,
      ['-m', 'pip', 'install', '--upgrade', '--disable-pip-version-check', pinnedSpec],
      { stdio: 'inherit' }
    );
    if (install.status !== 0) {
      process.exit(install.status ?? 1);
    }
  }
  const run = spawnSync(py, ['-m', 'dynamol.cli', ...args], { stdio: 'inherit' });
  process.exit(run.status ?? 0);
}

async function main() {
  let args = process.argv.slice(2);
  if (args.length === 1 && (args[0] === '--version' || args[0] === '-V')) {
    console.log(`dynamol ${VERSION}`);
    process.exit(0);
  }

  let downloadOnly = false;
  if (args.includes('--download-only')) {
    downloadOnly = true;
    args = args.filter((a) => a !== '--download-only');
  }

  if (process.env.DYNAMOL_USE_PYTHON !== '1') {
    try {
      const binPath = await ensureBinary();
      if (downloadOnly) {
        console.log(binPath);
        process.exit(0);
      }
      const child = spawn(binPath, args, { stdio: 'inherit' });
      child.on('exit', (code, signal) => {
        if (signal) {
          process.kill(process.pid, signal);
        } else {
          process.exit(code ?? 0);
        }
      });
      return;
    } catch (err) {
      console.warn(
        `[DynaMol] Native binary auto-fetch unavailable (${err instanceof Error ? err.message : String(err)}); trying Python fallback...`
      );
    }
  }

  runPythonFallback(downloadOnly ? ['--download-only', ...args] : args);
}

main();
