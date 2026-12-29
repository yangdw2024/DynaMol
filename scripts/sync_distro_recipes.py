#!/usr/bin/env python3
"""Synchronize and validate DynaMol conda-forge (rattler-build) & Homebrew recipes.

Modes:
1. `--check`: Verify version alignment and structural rules across:
   - `packaging/conda-forge/recipe.yaml` (CEP-13 / rattler-build v1 noarch PyPI recipe)
   - `packaging/homebrew/dynamol.rb` (Homebrew Formula for macOS arm64/x86_64 + Linux x86_64)
2. `--sync`: Update recipe version fields from root `Cargo.toml`.
3. `--stamp-release --sha256sums <SHA256SUMS.txt> --out-dir <dist>`:
   Inject real release tarball SHA-256 digests into `dist/dynamol.rb` so users can run:
   `brew install --formula https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol.rb`
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONDA_PYPI_RECIPE = REPO_ROOT / "packaging" / "conda-forge" / "recipe.yaml"
HOMEBREW_FORMULA = REPO_ROOT / "packaging" / "homebrew" / "dynamol.rb"

_SHA_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+)$")


def read_canonical_version(root: Path = REPO_ROOT) -> str:
    cargo_txt = (root / "Cargo.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', cargo_txt, re.M)
    if not m:
        raise RuntimeError("Could not extract workspace version from Cargo.toml")
    return m.group(1)


def parse_sha256sums_map(sums_text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in sums_text.splitlines():
        m = _SHA_LINE_RE.match(raw.strip())
        if m:
            out[Path(m.group(2).strip()).name] = m.group(1).lower()
    return out


def sync_recipe_versions(version: str, pypi_sdist_sha256: str | None = None) -> None:
    txt = CONDA_PYPI_RECIPE.read_text(encoding="utf-8")
    txt = re.sub(r'(^\s*version:\s*)"[^"]+"', rf'\1"{version}"', txt, flags=re.M)
    if pypi_sdist_sha256:
        txt = re.sub(
            r'(^\s*sha256:\s*)"?[0-9a-fA-F]{64}"?',
            rf"\g<1>{pypi_sdist_sha256.lower()}",
            txt,
            flags=re.M,
        )
    CONDA_PYPI_RECIPE.write_text(txt, encoding="utf-8")

    rb = HOMEBREW_FORMULA.read_text(encoding="utf-8")
    rb = re.sub(r'(^\s*version\s+)"[^"]+"', rf'\1"{version}"', rb, flags=re.M)
    rb = re.sub(
        r"/releases/download/v[0-9]+\.[0-9]+\.[0-9]+/",
        f"/releases/download/v{version}/",
        rb,
    )
    HOMEBREW_FORMULA.write_text(rb, encoding="utf-8")


def render_stamped_homebrew_formula(
    formula_text: str, version: str, sums_map: dict[str, str]
) -> str:
    required = {
        "macos-arm64": "dynamol-macos-arm64-cpu.tar.gz",
        "macos-x86_64": "dynamol-macos-x86_64-cpu.tar.gz",
        "linux-x86_64": "dynamol-linux-x86_64-cpu.tar.gz",
    }
    out = re.sub(r'(^\s*version\s+)"[^"]+"', rf'\1"{version}"', formula_text, flags=re.M)
    out = re.sub(
        r"/releases/download/v[0-9]+\.[0-9]+\.[0-9]+/",
        f"/releases/download/v{version}/",
        out,
    )
    for label, fname in required.items():
        digest = sums_map.get(fname)
        if not digest:
            raise ValueError(f"Missing SHA-256 entry for {fname} ({label}) in SHA256SUMS.txt")
        pattern = re.compile(
            rf'(url\s+"[^"]*{re.escape(fname)}"\s*\n\s*sha256\s+")([0-9a-fA-F]{{64}})(")'
        )
        out, count = pattern.subn(rf"\g<1>{digest}\g<3>", out, count=1)
        if count != 1:
            raise ValueError(f"Failed to stamp sha256 for {fname} in Homebrew formula")
    return out


def validate_recipes(expected_version: str) -> list[str]:
    errors: list[str] = []
    if not CONDA_PYPI_RECIPE.is_file():
        errors.append(f"Missing conda-forge rattler-build recipe: {CONDA_PYPI_RECIPE}")
    else:
        txt = CONDA_PYPI_RECIPE.read_text(encoding="utf-8")
        if "schema_version: 1" not in txt:
            errors.append("recipe.yaml: missing 'schema_version: 1' (CEP-13 rattler-build)")
        m = re.search(r'^\s*version:\s*"([^"]+)"', txt, re.M)
        if not m or m.group(1) != expected_version:
            errors.append(f"recipe.yaml: version={m.group(1) if m else None} != {expected_version}")
        if "license: MIT" not in txt:
            errors.append("recipe.yaml: missing 'license: MIT'")
        if "${{ python_min }}" not in txt:
            errors.append("recipe.yaml: missing CFEP-25 '${{ python_min }}' constraint")

    if not HOMEBREW_FORMULA.is_file():
        errors.append(f"Missing Homebrew formula: {HOMEBREW_FORMULA}")
    else:
        rb = HOMEBREW_FORMULA.read_text(encoding="utf-8")
        m = re.search(r'^\s*version\s+"([^"]+)"', rb, re.M)
        if not m or m.group(1) != expected_version:
            errors.append(f"dynamol.rb: version={m.group(1) if m else None} != {expected_version}")
        if f"/releases/download/v{expected_version}/" not in rb:
            errors.append(f"dynamol.rb: release URLs not aligned to v{expected_version}")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate or stamp DynaMol distro recipes")
    ap.add_argument("--check", action="store_true", help="Verify recipe versions and schema")
    ap.add_argument("--sync", action="store_true", help="Sync recipe versions to Cargo.toml")
    ap.add_argument("--pypi-sha256", default=None, help="Optional PyPI sdist sha256")
    ap.add_argument("--stamp-release", action="store_true", help="Stamp Homebrew formula from SHA256SUMS")
    ap.add_argument("--sha256sums", type=Path, default=None, help="Path to SHA256SUMS.txt")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for stamped dynamol.rb")
    args = ap.parse_args()

    ver = read_canonical_version()
    if args.sync:
        sync_recipe_versions(ver, args.pypi_sha256)
        print(f"[OK] Synced conda-forge & Homebrew recipes to v{ver}")

    if args.stamp_release:
        if not args.sha256sums or not args.out_dir:
            raise SystemExit("--stamp-release requires --sha256sums and --out-dir")
        sums_map = parse_sha256sums_map(args.sha256sums.read_text(encoding="utf-8"))
        stamped = render_stamped_homebrew_formula(
            HOMEBREW_FORMULA.read_text(encoding="utf-8"), ver, sums_map
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_rb = args.out_dir / "dynamol.rb"
        out_rb.write_text(stamped, encoding="utf-8")
        print(f"[OK] Stamped Homebrew formula -> {out_rb}")

    if args.check or not (args.sync or args.stamp_release):
        errs = validate_recipes(ver)
        if errs:
            for e in errs:
                print(f"[ERROR] {e}", file=sys.stderr)
            return 1
        print(f"[OK] Distro recipes (conda-forge CEP-13 + Homebrew) verified at v{ver}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
