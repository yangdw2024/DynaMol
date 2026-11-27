import hashlib
import json
import re
import sys
from pathlib import Path

root = Path(r"E:\YDW\Trae_gromacs_data\003_sa02")
output = Path(sys.argv[1])

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def parse_itp(path):
    sec = ""
    name = None
    atoms = []
    sections = {}
    directives = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        code = line.split(";", 1)[0].strip()
        if not code:
            continue
        if code.startswith("#"):
            directives.append({"line": lineno, "text": code})
            continue
        m = re.match(r"^\[\s*([^\]]+)\s*\]$", code)
        if m:
            sec = m.group(1).strip().lower()
            continue
        fields = code.split()
        if sec == "moleculetype" and name is None:
            name = fields[0]
        elif sec == "atoms" and fields[0].isdigit():
            if len(fields) < 8:
                raise ValueError(f"{path.name}:{lineno} insufficient atom fields")
            atoms.append({"residue": fields[3], "name": fields[4], "charge": float(fields[6])})
        elif sec in ("bonds", "pairs", "angles", "dihedrals", "constraints") and fields[0].isdigit():
            sections[sec] = sections.get(sec, 0) + 1
    if not name or not atoms:
        raise ValueError(f"Missing molecule or atoms: {path.name}")
    return {"file": path.name, "name": name, "atom_count": len(atoms),
            "partial_charge_nonzero": sum(a["charge"] != 0 for a in atoms),
            "charge_sum": round(sum(a["charge"] for a in atoms), 8),
            "sections": sections, "directives": directives, "atoms": atoms}

items = [parse_itp(root / n) for n in ("PM6-5.itp", "CF.itp", "L8B.itp", "DIO.itp")]
molecules = {item["name"]: item for item in items}
blocks = []
section = ""
for line in (root / "evap_100.top").read_text(encoding="utf-8").splitlines():
    code = line.split(";", 1)[0].strip()
    m = re.match(r"^\[\s*([^\]]+)\s*\]$", code)
    if m:
        section = m.group(1).strip().lower()
        continue
    if section == "molecules" and code and not code.startswith("#"):
        fields = code.split()
        if len(fields) >= 2:
            blocks.append({"name": fields[0], "molecules": int(fields[1])})
expected = sum(block["molecules"] * molecules[block["name"]]["atom_count"] for block in blocks)

def inspect_gro(name):
    result = {"file": name, "atom_header": 0, "lines_read": 0, "velocity_lines": 0,
              "atom_label_mismatch_count": 0, "first_mismatches": [], "cf_block_z": []}
    with (root / name).open("r", encoding="utf-8") as f:
        result["title"] = f.readline().rstrip("\r\n")
        result["atom_header"] = int(f.readline().strip())
        for bi, block in enumerate(blocks):
            structure = molecules[block["name"]]["atoms"]
            z_min, z_max = None, None
            for mi in range(block["molecules"]):
                z_sum = 0.0
                for ai, atom in enumerate(structure):
                    raw = f.readline().rstrip("\r\n")
                    if len(raw) < 44:
                        raise ValueError(f"{name}: short line at atom {result['lines_read']+1}")
                    result["lines_read"] += 1
                    if len(raw) >= 68 and raw[44:68].strip():
                        result["velocity_lines"] += 1
                    residue, atomname = raw[5:10].strip(), raw[10:15].strip()
                    if (residue, atomname) != (atom["residue"], atom["name"]):
                        result["atom_label_mismatch_count"] += 1
                        if len(result["first_mismatches"]) < 8:
                            result["first_mismatches"].append({"atom_1based": result["lines_read"],
                                "expected": [atom["residue"], atom["name"]], "observed": [residue, atomname],
                                "molecule_block": bi + 1})
                    if block["name"] == "CF":
                        z_sum += float(raw[36:44])
                if block["name"] == "CF":
                    z = z_sum / len(structure)
                    z_min = z if z_min is None else min(z_min, z)
                    z_max = z if z_max is None else max(z_max, z)
            if block["name"] == "CF":
                result["cf_block_z"].append({"block": bi + 1, "molecules": block["molecules"],
                                             "min_mean_z_nm": z_min, "max_mean_z_nm": z_max})
        result["box_line"] = f.readline().strip()
        result["extra_nonempty_lines"] = sum(bool(line.strip()) for line in f)
    result["expected_atom_count"] = expected
    result["header_matches_top_count"] = result["atom_header"] == expected
    return result

file_names = ["evap_100.top", "npt_sa01.mdp", "npt_sa01.log", "evap_100.gro", "npt_sa01.gro"] + [x["file"] for x in items]
result = {"scope": "Read-only structural label and count check; not a force-field or numerical validation.",
          "top_blocks_in_order": blocks,
          "molecule_types": [{k: v for k, v in item.items() if k != "atoms"} for item in items],
          "top_expected_atoms": expected,
          "gro_checks": [inspect_gro("evap_100.gro"), inspect_gro("npt_sa01.gro")],
          "sha256": {name: sha256(root / name) for name in file_names}}
output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))