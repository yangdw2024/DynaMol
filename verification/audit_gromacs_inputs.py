"""Read-only structural and neutrality audit of a GRO/TOP/ITP input set.

This tool reports input evidence. Force-field compatibility and scientific
validation require the corresponding engine implementation and comparisons.
"""
import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import re


def topology_lines(path, stack, sources):
    path = path.resolve(strict=True)
    if path in stack:
        raise ValueError(f"recursive include at {path}")
    sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        if line.startswith("#"):
            include = re.fullmatch(r'#include\s+"([^\"]+)"', line)
            if not include:
                raise ValueError(f"{path}:{number}: preprocessing directive needs explicit support")
            yield from topology_lines(path.parent / include[1], stack + [path], sources)
        else:
            yield line, f"{path}:{number}"


def topology(path):
    sources, templates, blocks = {}, {}, []
    section = ""
    current = None
    defaults = None
    function_column = {"bonds": 2, "pairs": 2, "angles": 3, "dihedrals": 4, "constraints": 2}
    for line, location in topology_lines(path, [], sources):
        if line.startswith("["):
            section = line.strip("[] ").lower()
            continue
        fields = line.split()
        if section == "defaults":
            if defaults is not None or len(fields) != 5:
                raise ValueError(f"{location}: expected one five-field defaults row")
            defaults = dict(zip(("nbfunc", "comb_rule", "gen_pairs", "fudge_lj", "fudge_qq"), fields))
        elif section == "moleculetype":
            if fields[0] in templates:
                raise ValueError(f"{location}: repeated molecule definition {fields[0]}")
            current = {"name": fields[0], "nrexcl": int(fields[1]), "atoms": [], "functions": {}}
            templates[fields[0]] = current
        elif section == "atoms":
            if current is None or len(fields) < 8:
                raise ValueError(f"{location}: this audit requires explicit atom charge and mass")
            charge, mass = Decimal(fields[6]), Decimal(fields[7])
            if not charge.is_finite() or not mass.is_finite() or mass <= 0:
                raise ValueError(f"{location}: invalid charge or mass")
            if int(fields[0]) != len(current["atoms"]) + 1:
                raise ValueError(f"{location}: noncontiguous local atom numbering")
            current["atoms"].append({"residue": fields[3], "name": fields[4], "charge": charge})
        elif section in function_column:
            if current is None:
                raise ValueError(f"{location}: interaction outside a molecule definition")
            identifier = fields[function_column[section]]
            counts = current["functions"].setdefault(section, Counter())
            counts[identifier] += 1
        elif section == "molecules":
            count = int(fields[1])
            if fields[0] not in templates or count < 0:
                raise ValueError(f"{location}: invalid molecule block")
            blocks.append({"name": fields[0], "count": count})
    if defaults is None or not blocks or any(not item["atoms"] for item in templates.values()):
        raise ValueError("incomplete topology")
    return defaults, templates, blocks, sources


def expected_atoms(templates, blocks):
    stable_molecule = 0
    for block_index, block in enumerate(blocks):
        for _ in range(block["count"]):
            stable_molecule += 1
            for atom in templates[block["name"]]["atoms"]:
                yield atom, stable_molecule, block_index


def inspect_gro(path, templates, blocks):
    expected_count = sum(len(templates[block["name"]]["atoms"]) * block["count"] for block in blocks)
    mismatches = []
    mismatch_count = 0
    examples = []
    with path.open(encoding="utf-8-sig") as stream:
        title = stream.readline().rstrip()
        count = int(stream.readline())
        if count != expected_count:
            raise ValueError(f"GRO has {count} atoms, topology expands to {expected_count}")
        for row_index, (atom, molecule_id, block_index) in enumerate(expected_atoms(templates, blocks), 1):
            line = stream.readline().rstrip("\r\n")
            if len(line) < 20:
                raise ValueError(f"incomplete GRO atom row {row_index}")
            residue, name = line[5:10].strip(), line[10:15].strip()
            label = int(line[15:20])
            if residue != atom["residue"][:5] or name != atom["name"][:5]:
                mismatch_count += 1
                if len(mismatches) < 10:
                    mismatches.append({"row": row_index, "actual": [residue, name],
                                       "expected": [atom["residue"], atom["name"]]})
            decimals = [i for i, char in enumerate(line[20:]) if char == "."]
            if len(decimals) < 3:
                raise ValueError(f"GRO coordinate precision unavailable at row {row_index}")
            width = decimals[1] - decimals[0]
            if width < 5 or decimals[2] - decimals[1] != width:
                raise ValueError(f"inconsistent GRO coordinate widths at row {row_index}")
            coordinates = [float(line[20 + k * width:20 + (k + 1) * width]) for k in range(3)]
            if not all(math.isfinite(value) for value in coordinates):
                raise ValueError(f"nonfinite GRO coordinate at row {row_index}")
            if row_index in (1, 100000, count):
                examples.append({"stable_atom_id": row_index, "display_atom_number": label,
                                 "stable_molecule_id": molecule_id, "source_block": block_index})
        box = list(map(float, stream.readline().split()))
        if len(box) not in (3, 9) or not all(math.isfinite(value) for value in box) or min(box[:3]) <= 0:
            raise ValueError("invalid GRO box")
        if any(line.strip() for line in stream):
            raise ValueError("unexpected records after GRO box")
    return {"title": title, "atoms": count, "mismatch_count": mismatch_count,
            "mismatch_examples": mismatches, "identity_examples": examples, "box": box}


def audit(top, gro, mdp):
    defaults, templates, blocks, sources = topology(top)
    geometry = inspect_gro(gro, templates, blocks)
    sources[str(gro.resolve())] = hashlib.sha256(gro.read_bytes()).hexdigest()
    limit = Decimal("1e-6")
    molecules = {}
    for name, item in templates.items():
        charge = sum((atom["charge"] for atom in item["atoms"]), Decimal(0))
        molecules[name] = {"atoms": len(item["atoms"]), "net_charge_e": str(charge),
                           "neutral_within_limit": abs(charge) < limit,
                           "functions": item["functions"]}
    net = sum((Decimal(molecules[block["name"]]["net_charge_e"]) * block["count"]
               for block in blocks), Decimal(0))
    settings = {}
    if mdp:
        sources[str(mdp.resolve())] = hashlib.sha256(mdp.read_bytes()).hexdigest()
        for raw in mdp.read_text(encoding="utf-8-sig").splitlines():
            line = raw.split(";", 1)[0].strip()
            if line:
                key, value = line.split("=", 1)
                settings[key.strip().lower().replace("_", "-")] = value.strip()
    neutral = abs(net) < limit and all(item["neutral_within_limit"] for item in molecules.values())
    structural = geometry["mismatch_count"] == 0
    return {"scope": "read-only structural and neutral-molecule input audit",
            "status": "CONSISTENT" if structural and neutral else "REQUIRES_REVIEW",
            "structural_consistency": structural, "neutrality_limit_e": str(limit),
            "neutral_molecule_policy": True, "neutrality_within_limit": neutral,
            "system_net_charge_e": str(net), "defaults": defaults, "molecules": molecules,
            "molecule_blocks": blocks, "geometry": geometry, "effective_mdp": settings,
            "source_sha256": sources}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=Path, required=True)
    parser.add_argument("--gro", type=Path, required=True)
    parser.add_argument("--mdp", type=Path)
    args = parser.parse_args()
    result = audit(args.top, args.gro, args.mdp)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(int(result["status"] != "CONSISTENT"))
