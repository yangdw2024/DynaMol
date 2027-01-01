"""Regression tests for governance drift and cross-ecosystem version parity checks."""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from verification import check_governance_drift as drift


def _write_minimal_manifests(root: pathlib.Path, version: str = "2.0.1") -> None:
    files = {
        "Cargo.toml": f'[workspace.package]\nversion = "{version}"\n',
        "crates/dynamol-cli/Cargo.toml": (
            f'[dependencies]\ndynamol-core = {{ path = "../dynamol-core", version = "{version}" }}\n'
        ),
        "packaging/pypi/pyproject.toml": f'[project]\nversion = "{version}"\n',
        "packaging/pypi/src/dynamol/__init__.py": f'__version__ = "{version}"\n',
        "packaging/pypi/src/dynamol/cli.py": f'VERSION = "{version}"\n',
        "npm/package.json": json.dumps({"name": "@yangdw2024/dynamol", "version": version}),
        "npm/index.js": f"export const VERSION = '{version}';\n",
        "CITATION.cff": f'version: "{version}"\n',
        "docs/index.html": f'<script>const DATA = {{"ver": "v{version}"}};</script>\n',
        "packaging/conda-forge/recipe.yaml": f'context:\n  version: "{version}"\n',
        "packaging/homebrew/dynamol.rb": (
            f'class Dynamol < Formula\n  version "{version}"\n'
            f'  url "https://example.invalid/releases/download/v{version}/dynamol.tar.gz"\nend\n'
        ),
    }
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


class GovernanceDriftTests(unittest.TestCase):
    def setUp(self) -> None:
        self.parent = pathlib.Path(__file__).resolve().parents[2] / ".cache/tmp"
        self.parent.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(prefix="gov-drift-", dir=self.parent)
        self.root = pathlib.Path(self.directory.name).resolve()

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_live_repo_passes_governance_and_version_parity(self) -> None:
        ver, errs = drift.check_version_manifest_parity(drift.REPO_ROOT)
        self.assertTrue(ver)
        self.assertEqual(errs, [])
        self.assertEqual(drift.main(), 0)

    def test_detects_manifest_and_recipe_version_drift(self) -> None:
        _write_minimal_manifests(self.root, "2.0.1")
        (self.root / "npm/index.js").write_text("export const VERSION = '2.0.0';\n", encoding="utf-8")
        (self.root / "packaging/pypi/src/dynamol/cli.py").write_text('VERSION = "2.0.0"\n', encoding="utf-8")
        (self.root / "packaging/homebrew/dynamol.rb").write_text(
            'class Dynamol < Formula\n  version "2.0.0"\n'
            '  url "https://example.invalid/releases/download/v2.0.0/dynamol.tar.gz"\nend\n',
            encoding="utf-8",
        )
        ver, errs = drift.check_version_manifest_parity(self.root)
        self.assertEqual(ver, "2.0.1")
        joined = "\n".join(errs)
        self.assertIn("npm/index.js", joined)
        self.assertIn("packaging/pypi/src/dynamol/cli.py", joined)
        self.assertIn("packaging/homebrew/dynamol.rb: version=", joined)
        self.assertIn("release URLs not aligned to v2.0.1", joined)

    def test_detects_stale_internal_crate_dep_version(self) -> None:
        _write_minimal_manifests(self.root, "2.0.1")
        (self.root / "crates/dynamol-cli/Cargo.toml").write_text(
            '[dependencies]\ndynamol-core = { path = "../dynamol-core", version = "2.0.0" }\n',
            encoding="utf-8",
        )
        _, errs = drift.check_version_manifest_parity(self.root)
        self.assertEqual(len(errs), 1)
        self.assertIn("crates/dynamol-cli/Cargo.toml", errs[0])


if __name__ == "__main__":
    unittest.main()
