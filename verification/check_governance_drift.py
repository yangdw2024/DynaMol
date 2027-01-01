#!/usr/bin/env python3
"""Lightweight zero-dependency governance & documentation anti-drift check for DynaMol.

Validates:
  1. `paper/paper.md` includes the 4 mandatory JOSS 2026 sections and stays <= 1,750 words.
  2. All cited `@Key` entries in `paper/paper.md` exist in `paper/paper.bib` with DOIs.
  3. `npm/package.json` declares `engines.node >= 20`.
  4. `THIRD_PARTY_LICENSES/NVIDIA_CUDA.txt` exists and is referenced by attribution & release workflow.
  5. `docs/VALIDATION.md` aligns macOS CI runner name with `macos-15-intel` (no `macos-latest`).
  6. `verification/run_opv_binary_vs_ternary_benchmark.py` docstring states `3,512` and `59` atoms.
  7. Root `FAILURE_LEDGER.md` quick index table matches all `[FL-XXX]` detail sections.
  8. Cross-ecosystem version & distro recipe parity (`Cargo.toml`, `crates/*/Cargo.toml`,
     `packaging/pypi/*`, `npm/*`, `CITATION.cff`, `docs/index.html`, conda-forge, Homebrew).
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _parse_node_major(engine_spec: str) -> int:
    m = re.search(r">=\s*(\d+)", engine_spec)
    if not m:
        raise AssertionError(f"Unrecognized engines.node spec: {engine_spec!r}")
    return int(m.group(1))


def check_version_manifest_parity(repo_root: pathlib.Path = REPO_ROOT) -> tuple[str, list[str]]:
    """Verify workspace Cargo.toml version matches all SDK, docs, crate & distro manifests."""
    errors: list[str] = []
    cargo_txt = (repo_root / "Cargo.toml").read_text(encoding="utf-8")
    m_cargo = re.search(r'(?m)^version\s*=\s*"([^"]+)"', cargo_txt)
    if not m_cargo:
        return ("", ["Cargo.toml: could not extract workspace version"])
    expected = m_cargo.group(1)

    regex_checks = [
        ("packaging/pypi/pyproject.toml", r'(?m)^version\s*=\s*"([^"]+)"'),
        ("packaging/pypi/src/dynamol/__init__.py", r'(?m)^__version__\s*=\s*"([^"]+)"'),
        ("packaging/pypi/src/dynamol/cli.py", r'(?m)^VERSION\s*=\s*"([^"]+)"'),
        ("npm/index.js", r"VERSION\s*=\s*'([^']+)'"),
        ("CITATION.cff", r'(?m)^version:\s*"([^"]+)"'),
        ("docs/index.html", r'"ver":\s*"v([^"]+)"'),
        ("packaging/conda-forge/recipe.yaml", r'(?m)^\s*version:\s*"([^"]+)"'),
        ("packaging/homebrew/dynamol.rb", r'(?m)^\s*version\s+"([^"]+)"'),
    ]
    for rel, pat in regex_checks:
        p = repo_root / rel
        if not p.is_file():
            errors.append(f"Missing versioned manifest: {rel}")
            continue
        m = re.search(pat, p.read_text(encoding="utf-8"))
        found = m.group(1) if m else None
        if found != expected:
            errors.append(f"{rel}: version={found!r} != {expected!r}")

    npm_pkg_path = repo_root / "npm" / "package.json"
    if not npm_pkg_path.is_file():
        errors.append("Missing versioned manifest: npm/package.json")
    else:
        npm_ver = json.loads(npm_pkg_path.read_text(encoding="utf-8")).get("version")
        if npm_ver != expected:
            errors.append(f"npm/package.json: version={npm_ver!r} != {expected!r}")

    hb_path = repo_root / "packaging" / "homebrew" / "dynamol.rb"
    if hb_path.is_file():
        hb_txt = hb_path.read_text(encoding="utf-8")
        if f"/releases/download/v{expected}/" not in hb_txt:
            errors.append(f"packaging/homebrew/dynamol.rb: release URLs not aligned to v{expected}")

    crates_dir = repo_root / "crates"
    if crates_dir.is_dir():
        for crate_toml in sorted(crates_dir.glob("*/Cargo.toml")):
            txt = crate_toml.read_text(encoding="utf-8")
            for m in re.finditer(r'dynamol-[a-z]+\s*=\s*\{[^}]*version\s*=\s*"([^"]+)"', txt):
                if m.group(1) != expected:
                    rel = crate_toml.relative_to(repo_root).as_posix()
                    errors.append(f"{rel}: stale internal dep version {m.group(0)} (expected {expected})")

    return expected, errors


def main() -> int:
    errors: list[str] = []

    # 1. JOSS 2026 paper.md sections & word count
    paper_md = (REPO_ROOT / "paper" / "paper.md").read_text(encoding="utf-8")
    parts = paper_md.split("---", 2)
    body = parts[2] if len(parts) == 3 else paper_md
    word_count = len(body.split())
    if word_count > 1750:
        errors.append(f"paper/paper.md body word count {word_count} exceeds 1,750 limit")

    for section in (
        "# State of the field",
        "# Software design",
        "# Research impact statement",
        "# AI usage disclosure",
    ):
        if section not in paper_md:
            errors.append(f"paper/paper.md missing mandatory JOSS 2026 section: {section}")

    # 2. BibTeX keys & DOIs
    paper_bib = (REPO_ROOT / "paper" / "paper.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", paper_bib))
    cited_keys = set(re.findall(r"@([A-Z][A-Za-z0-9]+)", paper_md))
    missing_bib = sorted(cited_keys - bib_keys)
    if missing_bib:
        errors.append(f"paper/paper.md cites missing BibTeX keys: {missing_bib}")
    for entry in (e for e in re.split(r"(?m)^@", paper_bib) if e.strip()):
        if "doi" not in entry.lower():
            errors.append(f"BibTeX entry missing DOI: {entry[:50].strip()}")

    # 3. npm engines.node >= 20
    npm_pkg = json.loads((REPO_ROOT / "npm" / "package.json").read_text(encoding="utf-8"))
    node_spec = str(npm_pkg.get("engines", {}).get("node", ""))
    try:
        node_major = _parse_node_major(node_spec)
        if node_major < 20:
            errors.append(f"npm/package.json engines.node={node_spec!r} must be >=20")
    except AssertionError as exc:
        errors.append(str(exc))

    # 4. NVIDIA CUDA license file & references
    cuda_lic = REPO_ROOT / "THIRD_PARTY_LICENSES" / "NVIDIA_CUDA.txt"
    if not cuda_lic.is_file():
        errors.append("Missing THIRD_PARTY_LICENSES/NVIDIA_CUDA.txt")
    attr_txt = (REPO_ROOT / "docs" / "THIRD_PARTY_ATTRIBUTION.md").read_text(encoding="utf-8")
    if "NVIDIA_CUDA.txt" not in attr_txt:
        errors.append("docs/THIRD_PARTY_ATTRIBUTION.md does not reference NVIDIA_CUDA.txt")
    rel_txt = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    if "THIRD_PARTY_LICENSES" not in rel_txt:
        errors.append(".github/workflows/release.yml does not bundle THIRD_PARTY_LICENSES")

    # 5. VALIDATION.md macOS runner alignment
    val_txt = (REPO_ROOT / "docs" / "VALIDATION.md").read_text(encoding="utf-8")
    if "macos-15-intel" not in val_txt:
        errors.append("docs/VALIDATION.md missing macos-15-intel runner reference")
    if "macos-latest" in val_txt:
        errors.append("docs/VALIDATION.md still contains stale macos-latest reference")

    # 6. Benchmark docstring atom-count honesty check
    bench_txt = (REPO_ROOT / "verification" / "run_opv_binary_vs_ternary_benchmark.py").read_text(encoding="utf-8")
    doc_head = bench_txt.split("def write_ternary_kit", 1)[0]
    if "3,512" not in doc_head or "59" not in doc_head:
        errors.append("run_opv_binary_vs_ternary_benchmark.py docstring missing 3,512 or 59")
    if "3,528" in doc_head or "61 explicit atoms" in doc_head:
        errors.append("run_opv_binary_vs_ternary_benchmark.py docstring retains stale 3,528 or 61 atom count")

    # 7. FAILURE_LEDGER.md quick-index vs detail-section parity
    ledger_txt = (REPO_ROOT / "FAILURE_LEDGER.md").read_text(encoding="utf-8")
    if "## 失败记录详情" not in ledger_txt:
        errors.append("FAILURE_LEDGER.md missing '## 失败记录详情' section")
    else:
        index_part, detail_part = ledger_txt.split("## 失败记录详情", 1)
        index_ids = set(re.findall(r"(?m)^\|\s*`(FL-\d+)`\s*\|", index_part))
        detail_ids = set(re.findall(r"(?m)^###\s*`\[(FL-\d+)\]`", detail_part))
        missing_in_index = sorted(detail_ids - index_ids)
        missing_in_detail = sorted(index_ids - detail_ids)
        if missing_in_index:
            errors.append(f"FAILURE_LEDGER.md detail entries missing from quick index: {missing_in_index}")
        if missing_in_detail:
            errors.append(f"FAILURE_LEDGER.md quick index entries missing from details: {missing_in_detail}")

    # 8. Cross-ecosystem version & distro recipe parity
    canonical_ver, ver_errors = check_version_manifest_parity(REPO_ROOT)
    errors.extend(ver_errors)

    if errors:
        print("GOVERNANCE DRIFT CHECK FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"GOVERNANCE_DRIFT_CHECK_PASS "
        f"(version=v{canonical_ver}, paper_words={word_count}/1750, citations={len(cited_keys)}/{len(bib_keys)}, node={node_spec})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
