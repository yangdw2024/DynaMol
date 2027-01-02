"""Scientific consistency and E2E CLI regression tests for DynaMol verification oracles."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

from verification import m3_ewald_oracle
from verification import verify_bonded
from verification import verify_m3_ewald_reference


REPO_ROOT = Path(__file__).resolve().parents[2]
M3_FIXTURE = REPO_ROOT / "verification" / "fixtures" / "m3-ewald" / "cubic-neutral"
BONDED_FIXTURES = REPO_ROOT / "verification" / "fixtures" / "bonded"


def _find_dynamol_binary() -> Path | None:
    env_bin = os.environ.get("DYNAMOL_BINARY", "").strip()
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin).resolve()
    exe = "dynamol.exe" if os.name == "nt" else "dynamol"
    for rel in (
        Path(".cache/cargo_target/release") / exe,
        Path("target/release") / exe,
        Path(".cache/cargo_target/debug") / exe,
        Path("target/debug") / exe,
    ):
        cand = REPO_ROOT / rel
        if cand.is_file():
            return cand.resolve()
    on_path = shutil.which("dynamol")
    return Path(on_path).resolve() if on_path else None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class M3EwaldOracleConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ref = json.loads((M3_FIXTURE / "reference.json").read_text(encoding="utf-8"))

    def test_m3_ewald_oracle_matches_frozen_gromacs_reference(self) -> None:
        for name, expected in self.ref["inputs_sha256"].items():
            self.assertEqual(_sha256(M3_FIXTURE / name), expected, f"altered input {name}")
        for name, expected in self.ref["gromacs_output_sha256"].items():
            self.assertEqual(_sha256(M3_FIXTURE / name), expected, f"altered output {name}")

        oracle = m3_ewald_oracle.solve(
            self.ref["positions_nm"],
            self.ref["charges_e"],
            self.ref["box_nm"][0],
            set(),
            {},
            cutoff=self.ref["cutoff_nm"],
            rtol=self.ref["ewald_rtol"],
            modes=self.ref["modes"],
        )

        self.assertLess(abs(oracle["potential"] - self.ref["potential_kj_mol"]), 1e-6)
        max_f = verify_m3_ewald_reference.maximum_difference(
            oracle["forces"], self.ref["forces_kj_mol_nm"]
        )
        max_w = verify_m3_ewald_reference.maximum_difference(
            oracle["virial"], self.ref["virial_kj_mol"]
        )
        self.assertLess(max_f, 1e-5)
        self.assertLess(max_w, 1e-5)

        # Newton's third law (net force = 0) and virial tensor symmetry.
        n_atoms = len(self.ref["positions_nm"])
        for axis in range(3):
            net_f = math.fsum(oracle["forces"][3 * i + axis] for i in range(n_atoms))
            self.assertLess(abs(net_f), 1e-11)
        for a in range(3):
            for b in range(a + 1, 3):
                self.assertLess(abs(oracle["virial"][3 * a + b] - oracle["virial"][3 * b + a]), 1e-11)

    def test_m3_ewald_oracle_analytic_vs_finite_difference(self) -> None:
        # Use modes=10 so central FD across all 4*3 coordinates + box scale finishes in <0.5s
        # while verifying exact analytic-to-FD self-consistency of the truncated Ewald sum.
        fast_ref = dict(self.ref)
        fast_ref["modes"] = 10
        diag = verify_m3_ewald_reference.finite_difference_diagnostics(fast_ref)
        self.assertLess(diag["max_force_coordinate_fd_abs"], 1e-7)
        self.assertLess(diag["isotropic_virial_trace_abs"], 1e-7)

    def test_m3_ewald_oracle_excluded_and_scaled_14_pair_algebra(self) -> None:
        positions = self.ref["positions_nm"]
        charges = self.ref["charges_e"]
        length = self.ref["box_nm"][0]
        opts = dict(cutoff=self.ref["cutoff_nm"], rtol=self.ref["ewald_rtol"], modes=8)

        u_zero = m3_ewald_oracle.solve(positions, charges, length, {(0, 1)}, {}, **opts)["potential"]
        u_half = m3_ewald_oracle.solve(positions, charges, length, {(0, 1)}, {(0, 1): 0.5}, **opts)["potential"]

        delta = [a - b for a, b in zip(positions[0], positions[1], strict=True)]
        delta = [d - length * round(d / length) for d in delta]
        r01 = math.sqrt(math.fsum(d * d for d in delta))
        expected_shift = 0.5 * m3_ewald_oracle.COULOMB * charges[0] * charges[1] / r01
        self.assertAlmostEqual(u_half - u_zero, expected_shift, places=11)

    def test_m3_ewald_oracle_rejects_invalid_inputs(self) -> None:
        pos = [[0.1, 0.2, 0.3], [0.6, 0.2, 0.3]]
        with self.assertRaisesRegex(ValueError, "neutral cubic"):
            m3_ewald_oracle.solve(pos, [1.0, -0.5], 3.0, set(), {}, modes=4)
        with self.assertRaisesRegex(ValueError, "neutral cubic"):
            m3_ewald_oracle.solve(pos, [1.0, -1.0], 2.0, set(), {}, cutoff=1.0, modes=4)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            m3_ewald_oracle.solve([[0.1, 0.1, 0.1], [0.1, 0.1, 0.1]], [1.0, -1.0], 3.0, set(), {}, modes=4)
        with self.assertRaisesRegex(ValueError, "excluded pairs"):
            m3_ewald_oracle.solve(pos, [1.0, -1.0], 3.0, {(1, 0)}, {}, modes=4)
        with self.assertRaisesRegex(ValueError, "scaled Coulomb"):
            m3_ewald_oracle.solve(pos, [1.0, -1.0], 3.0, set(), {(0, 1): 0.5}, modes=4)
        with self.assertRaisesRegex(ValueError, "scaled Coulomb"):
            m3_ewald_oracle.solve(pos, [1.0, -1.0], 3.0, {(0, 1)}, {(0, 1): -0.5}, modes=4)


class CompiledCliScientificConsistencyTests(unittest.TestCase):
    def test_bonded_cli_matches_frozen_gromacs_double_reference(self) -> None:
        binary = _find_dynamol_binary()
        if binary is None:
            self.skipTest("compiled dynamol binary not present")
        report = verify_bonded.verify(binary, BONDED_FIXTURES)
        self.assertTrue(report["passed"])
        self.assertGreaterEqual(len(report["cases"]), 8)
        for row in report["cases"]:
            self.assertLessEqual(row["errors"]["energy"], 1e-9, row["case"])
            self.assertLessEqual(row["errors"]["force"], 1e-9, row["case"])
            self.assertLessEqual(row["errors"]["virial"], 1e-9, row["case"])

    def test_ecosystem_e2e_contracts_pass_with_compiled_binary(self) -> None:
        binary = _find_dynamol_binary()
        if binary is None:
            self.skipTest("compiled dynamol binary not present")
        script = REPO_ROOT / "verification" / "verify_ecosystem_e2e_contracts.py"
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", str(script), "--binary", str(binary)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("ECOSYSTEM CONTRACTS E2E PASS", proc.stdout)


if __name__ == "__main__":
    unittest.main()
