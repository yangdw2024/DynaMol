"""Cross-platform Python CLI launcher for the native Rust/CUDA DynaMol binary."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

VERSION = "1.21.0"
REPO = "yangdw2024/DynaMol"


def _has_local_nvidia_gpu() -> bool:
    pref = (os.environ.get("DYNAMOL_VARIANT") or os.environ.get("DYNAMOL_ACCEL") or "auto").strip().lower()
    if pref == "cpu":
        return False
    if pref == "cuda":
        return True
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        res = subprocess.run(
            ["nvidia-smi", "-L"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def _release_asset_candidates() -> list[str]:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    want_cuda = _has_local_nvidia_gpu()
    if sys_name == "windows" and machine in {"x86_64", "amd64"}:
        return (
            ["dynamol-windows-x86_64-cuda.zip", "dynamol-windows-x86_64-cpu.zip"]
            if want_cuda
            else ["dynamol-windows-x86_64-cpu.zip"]
        )
    if sys_name == "linux" and machine in {"x86_64", "amd64"}:
        return (
            ["dynamol-linux-x86_64-cuda.tar.gz", "dynamol-linux-x86_64-cpu.tar.gz"]
            if want_cuda
            else ["dynamol-linux-x86_64-cpu.tar.gz"]
        )
    if sys_name == "darwin" and machine in {"arm64", "aarch64"}:
        return ["dynamol-macos-arm64-cpu.tar.gz"]
    if sys_name == "darwin" and machine in {"x86_64", "amd64"}:
        return ["dynamol-macos-x86_64-cpu.tar.gz"]
    raise RuntimeError(
        f"No prebuilt archive for {platform.system()} {platform.machine()}. "
        f"Set DYNAMOL_BIN or install from source via https://github.com/{REPO}"
    )


def _exe_name() -> str:
    return "dynamol.exe" if sys.platform == "win32" else "dynamol"


def _default_cache_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return base / "DynaMol" / f"v{VERSION}"


def _find_exe(root: Path) -> Path | None:
    if not root.exists():
        return None
    exe = _exe_name()
    direct = root / exe
    if direct.is_file():
        return direct
    for match in root.rglob(exe):
        if match.is_file():
            return match
    return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def _fetch_expected_sha256(asset: str) -> str | None:
    sums_url = f"https://github.com/{REPO}/releases/download/v{VERSION}/SHA256SUMS.txt"
    req = urllib.request.Request(sums_url, headers={"User-Agent": f"dynamol-pypi/{VERSION}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[-1].lstrip("*") == asset:
            return parts[0].lower()
    return None


def ensure_binary(cache_dir: Path | None = None) -> Path:
    """Locate a local `dynamol` binary or download and verify the official release archive."""
    explicit = (os.environ.get("DYNAMOL_BIN") or os.environ.get("DYNAMOL_BINARY") or "").strip()
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"DYNAMOL_BIN/DYNAMOL_BINARY points to missing file: {path}")
        return path

    on_path = shutil.which(_exe_name())
    if on_path:
        return Path(on_path)

    target_dir = cache_dir or _default_cache_dir()
    cached = _find_exe(target_dir)
    if cached is not None:
        return cached

    candidates = _release_asset_candidates()
    target_dir.mkdir(parents=True, exist_ok=True)
    base_resolved = target_dir.resolve()
    last_err: Exception | None = None

    for asset in candidates:
        expected_sha = _fetch_expected_sha256(asset)
        if not expected_sha:
            continue
        asset_url = f"https://github.com/{REPO}/releases/download/v{VERSION}/{asset}"
        archive_path = target_dir / asset
        part_path = target_dir / f"{asset}.part"
        try:
            print(f"Downloading DynaMol v{VERSION} ({asset}) from {asset_url} ...", file=sys.stderr)
            urllib.request.urlretrieve(asset_url, part_path)
            actual_sha = _sha256_file(part_path)
            if actual_sha != expected_sha:
                part_path.unlink(missing_ok=True)
                raise RuntimeError(f"SHA-256 mismatch for {asset}: expected {expected_sha}, got {actual_sha}")
            shutil.move(str(part_path), str(archive_path))

            if asset.endswith(".zip"):
                with zipfile.ZipFile(archive_path, "r") as zf:
                    for member in zf.infolist():
                        dest = (base_resolved / member.filename).resolve()
                        if not str(dest).startswith(str(base_resolved)):
                            raise RuntimeError(f"Unsafe zip member path: {member.filename}")
                    zf.extractall(base_resolved)
            else:
                with tarfile.open(archive_path, "r:gz") as tf:
                    for member in tf.getmembers():
                        dest = (base_resolved / member.name).resolve()
                        if not str(dest).startswith(str(base_resolved)):
                            raise RuntimeError(f"Unsafe tar member path: {member.name}")
                    if sys.version_info >= (3, 12):
                        tf.extractall(base_resolved, filter="data")
                    else:
                        tf.extractall(base_resolved)

            exe = _find_exe(target_dir)
            if exe is None:
                raise RuntimeError(f"{_exe_name()} not found after extracting {archive_path}")
            if sys.platform != "win32":
                exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            probe = subprocess.run(
                [str(exe), "--version"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
            if probe.returncode != 0:
                exe.unlink(missing_ok=True)
                shutil.rmtree(target_dir / "lib", ignore_errors=True)
                for stale in target_dir.glob("*.dll"):
                    stale.unlink(missing_ok=True)
                print(
                    f"[DynaMol] Runtime probe failed for {asset}; falling back to multi-core CPU binary.",
                    file=sys.stderr,
                )
                raise RuntimeError(
                    f"{asset} runtime probe failed; falling back to multi-core CPU binary"
                )
            return exe
        except Exception as exc:
            last_err = exc
            continue

    if last_err is not None:
        raise last_err
    raise RuntimeError(f"No checksum entry found for {candidates} in v{VERSION} SHA256SUMS.txt")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) == 1 and args[0] in {"--version", "-V"}:
        print(f"dynamol {VERSION}")
        return 0
    download_only = False
    if "--download-only" in args:
        download_only = True
        args = [a for a in args if a != "--download-only"]
    try:
        exe = ensure_binary()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if download_only:
        print(str(exe))
        return 0
    proc = subprocess.run([str(exe), *args], check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
