"""Regression for repeated molecule blocks, wrapped labels and read-only audits."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from verification.audit_gromacs_inputs import audit


class InputAuditTests(unittest.TestCase):
    def setUp(self):
        self.parent = Path(__file__).resolve().parents[2] / ".cache/tmp"
        self.directory = tempfile.TemporaryDirectory(prefix="input-audit-", dir=self.parent)
        self.folder = Path(self.directory.name).resolve()
        self.folder.relative_to(self.parent.resolve())
        self.top = self.folder / "system.top"
        self.gro = self.folder / "frame.gro"
        (self.folder / "CF.itp").write_text(
            "[ moleculetype ]\nCF 1\n[ atoms ]\n1 c 1 CF C1 1 0.00000000 12.0\n",
            encoding="ascii")
        self.top.write_text('[ defaults ]\n1 2 yes 1 1\n#include "CF.itp"\n'
                            '[ system ]\ntest\n[ molecules ]\nCF 1\nCF 1\n', encoding="ascii")
        rows = ["input-audit regression", "2"]
        for index, label in enumerate((1, 0)):
            rows.append(f"{index + 1:5d}{'CF':<5}{'C1':>5}{label:5d}"
                        f"{0.2 + index:10.5f}{0.3:10.5f}{0.4:10.5f}")
        rows.append("4 4 4")
        self.gro.write_text("\n".join(rows) + "\n", encoding="ascii")

    def tearDown(self):
        self.folder.relative_to(self.parent.resolve())
        self.directory.cleanup()

    def test_repeated_blocks_and_wrapped_labels_keep_identity(self):
        before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in self.folder.iterdir()}
        result = audit(self.top, self.gro, None)
        self.assertEqual(result["status"], "CONSISTENT")
        self.assertEqual(result["molecule_blocks"], [{"name": "CF", "count": 1}] * 2)
        self.assertEqual(result["geometry"]["identity_examples"][-1]["stable_atom_id"], 2)
        self.assertEqual(result["geometry"]["identity_examples"][-1]["display_atom_number"], 0)
        after = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in self.folder.iterdir()}
        self.assertEqual(before, after)

    def test_net_charge_is_reported_without_normalizing_input(self):
        path = self.folder / "CF.itp"
        path.write_text(path.read_text().replace("0.00000000", "0.00000371"), encoding="ascii")
        before = path.read_bytes()
        result = audit(self.top, self.gro, None)
        self.assertEqual(result["status"], "REQUIRES_REVIEW")
        self.assertEqual(result["system_net_charge_e"], "0.00000742")
        self.assertEqual(before, path.read_bytes())

    def test_include_cycle_is_rejected(self):
        (self.folder / "CF.itp").write_text('#include "system.top"\n', encoding="ascii")
        with self.assertRaisesRegex(ValueError, "recursive include"):
            audit(self.top, self.gro, None)


if __name__ == "__main__":
    unittest.main()
