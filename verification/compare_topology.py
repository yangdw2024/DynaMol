"""Compare dynamol inspect --details with a GROMACS 2026 gmx_d dump -s of the same frame.

Uses the precision actually printed for each value. The vector hash requires
the dump to resolve every input coordinate and velocity at the GRO precision.
"""
import argparse
import hashlib
import json
import math
import re
import struct
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

FIELDS = {
    "BONDS": ("b0A", "cbA"),
    "ANGLES": ("thA", "ctA"),
    "PDIHS": ("phiA", "cpA", "mult"),
    "PIDIHS": ("phiA", "cpA", "mult"),
    "LJ14": ("c6A", "c12A"),
}
KIND = {("bonds", 1): "BONDS", ("angles", 1): "ANGLES", ("dihedrals", 9): "PDIHS",
        ("dihedrals", 4): "PIDIHS", ("pairs", 1): "LJ14"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def printed(value, token, label):
    """gmx dump rounds to the last decimal place shown in the token."""
    expected = Decimal(token)
    unit = Decimal(10) ** expected.as_tuple().exponent
    delta = abs(Decimal(str(value)) - expected)
    slack = Decimal.from_float(8 * math.ulp(float(value)))
    check(delta <= unit / 2 + slack, f"{label}: {value} vs {token}")


def read_dump(path):
    templates, blocks, params = {}, [], {}
    hashes = {k: hashlib.sha256() for k in ("x", "v")}
    rows = Counter()
    box = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            s = line.strip()
            if m := re.fullmatch(r'#atoms\s*=\s*(\d+)', s):
                total = int(m[1])
            elif m := re.fullmatch(r'moltype\s*=\s*\d+ "(.+)"', s):
                block = m[1]
            elif m := re.fullmatch(r'#molecules\s*=\s*(\d+)', s):
                blocks.append((block, int(m[1])))
            elif m := re.fullmatch(r'functype\[(\d+)\]=(\w+), (.*)', s):
                if m[2] in FIELDS:
                    kv = dict(re.findall(r'(\w+)=\s*([^, ]+)', m[3]))
                    params[int(m[1])] = (m[2], [kv[k] for k in FIELDS[m[2]]])
            elif line.startswith('      name="'):
                name = s.split('"')[1]
                t = templates[name] = dict(names=[], types=[], atoms=[], residues=[], terms=defaultdict(list), exclusions={})
            elif m := re.match(r'atom\[\s*(\d+)\]=\{type=.*?, m=\s*([^,]+), q=\s*([^,]+),.*?resind=\s*(\d+)', s):
                check(len(t["atoms"]) == int(m[1]), "atom index")
                t["atoms"].append((m[2], m[3], int(m[4])))
            elif m := re.fullmatch(r'atom\[(\d+)\]=\{name="([^"]+)"\}', s):
                t["names"].append(m[2])
            elif m := re.match(r'type\[(\d+)\]=\{name="([^"]+)"', s):
                t["types"].append(m[2])
            elif m := re.match(r'residue\[(\d+)\]=\{name="([^"]+)", nr=\s*(\d+)', s):
                t["residues"].append((m[2],int(m[3])))
            elif m := re.match(r'excls\[(\d+)\]\[num=(\d+)\]=\{(.*)', s):
                entries = m[3]
                while not entries.endswith("}"):
                    entries += next(source).strip()
                ids = [int(i) + 1 for i in entries[:-1].split(",") if i.strip()]
                check(len(ids) == int(m[2]), "TPR exclusion count")
                t["exclusions"][1 + int(m[1])] = set(ids)
            elif m := re.fullmatch(r'\d+ type=(\d+) \((\w+)\)\s+([\d ]+)', s):
                kind, values = params[int(m[1])]
                check(m[2] == kind, "force function index")
                ids = tuple(1+int(i) for i in m[3].split())
                t["terms"][kind, ids].append(values)
            elif m := re.fullmatch(r'(x|v|box)\[\s*(\d+)\]=\{([^}]+)\}', s):
                which = m[1]
                check(int(m[2]) == rows[which], f"out-of-order {which} vector")
                rows[which] += 1
                values = [v.strip() for v in m[3].split(",")]
                if which == "box":
                    box.append(values)
                else:
                    xyz = [float(v) or 0.0 for v in values]
                    hashes[which].update(struct.pack("<3d", *xyz))
    return total, blocks, templates, rows, hashes, box


def check_template(name, local, reference, doc):
    atoms = local["atoms"]
    for field in ("atoms", "types", "names"):
        check(len(atoms) == len(reference[field]), f"{name} {field} count")
    for i, atom in enumerate(atoms):
        mass, charge, residue = reference["atoms"][i]
        check((atom["nr"], atom["name"], atom["atom_type"]) ==
              (i+1, reference["names"][i], reference["types"][i]), f"{name} atom {i+1}")
        check((atom["residue"], atom["resnr"]) == reference["residues"][residue], "residue")
        printed(atom["mass"], mass, f"{name} mass {i+1}")
        printed(atom["charge"], charge, f"{name} charge {i+1}")
    bonds = defaultdict(set)
    explicit_exclusions = defaultdict(set)
    terms = defaultdict(list)
    zeros = Counter()
    for term in local["terms"]:
        ids = tuple(term["atoms"])
        if term["kind"] == "exclusions":
            for other in ids[1:]:
                explicit_exclusions[ids[0]].add(other)
                explicit_exclusions[other].add(ids[0])
            continue
        kind = KIND[term["kind"], term["function"]]
        if kind == "BONDS":
            a,b = ids
            bonds[a].add(b)
            bonds[b].add(a)
        values = term["params"]
        if kind == "LJ14":
            if values:
                sigma, eps = values
            else:
                a, b = [doc["types"][atoms[i-1]["atom_type"]] for i in ids]
                sigma = (a["sigma"] + b["sigma"]) / 2
                eps = doc["defaults"]["fudge_lj"] * math.sqrt(a["epsilon"] * b["epsilon"])
            values = [4 * eps * sigma**power for power in (6,12)]
        terms[kind, ids].append(values)
    check(terms.keys() >= reference["terms"].keys(), f"{name} TPR has unexpected atom tuples")
    compared = Counter()
    for key, values in terms.items():
        kind, ids = key
        actual = reference["terms"].get(key, [])
        if len(values) != len(actual) and kind in ("PDIHS","PIDIHS"):
            zeros[kind] += sum(v[1] == 0 for v in values)
            values = [v for v in values if v[1] != 0]
        check(len(values) == len(actual), f"{name} {key}: {len(values)} input vs {len(actual)} TPR")
        for a,b in zip(values,actual,strict=True):
            for value, token in zip(a,b,strict=True):
                printed(value, token, f"{name} {kind} {ids}")
        compared[kind] += len(actual)
    excluded_pairs = 0
    for atom in range(1,len(atoms)+1):
        visited = {atom}
        frontier = {atom}
        for _ in range(local["nrexcl"]):
            frontier = {v for u in frontier for v in bonds[u]} - visited
            if not frontier:
                break
            visited.update(frontier)
        visited.update(explicit_exclusions[atom])
        check(visited == reference["exclusions"][atom], f"{name} exclusions for {atom}")
        excluded_pairs += sum(other > atom for other in visited)
    if "normalized_templates" in doc:
        normalized = doc["normalized_templates"][name]
        exclusions = normalized["exclusions"]
        check(len(exclusions) == len(atoms), f"{name} normalized exclusion row count")
        for i,row in enumerate(exclusions,1):
            expected = sorted(j-1 for j in reference["exclusions"][i])
            check(row == expected, f"{name} normalized exclusions {i}")
        raw_pairs = [t for t in local["terms"] if t["kind"] == "pairs"]
        pairs = normalized["pairs"]
        check(len(pairs) == len(raw_pairs), f"{name} normalized pair count")
        compiled = defaultdict(list)
        for pair,raw in zip(pairs,raw_pairs,strict=True):
            ids = tuple(raw["atoms"])
            check(pair["atoms"] == [i-1 for i in ids], f"{name} pair indices")
            check(pair["source"] == raw["source"], f"{name} pair source")
            check(pair["origin"] == ("explicit" if raw["params"] else "generated"), f"{name} pair origin")
            expected = terms["LJ14",ids][len(compiled[ids])]
            for key,value in zip(("c6_kj_mol_nm6","c12_kj_mol_nm12"),expected,strict=True):
                check(math.isclose(pair[key],value,rel_tol=1e-14,abs_tol=0.0), f"{name} resolved {key}")
            compiled[ids].append([pair["c6_kj_mol_nm6"],pair["c12_kj_mol_nm12"]])
        for ids,values in compiled.items():
            actual = reference["terms"]["LJ14",ids]
            check(len(values) == len(actual), f"{name} resolved LJ14 count")
            for a,b in zip(values,actual,strict=True):
                for value,token in zip(a,b,strict=True):
                    printed(value,token,f"{name} normalized LJ14 {ids}")
    return {"compiled_terms_checked": compared, "omitted_zero_amplitude_terms": zeros,
            "excluded_unordered_nonself_pairs": excluded_pairs,
            "normalized_input_checked": "normalized_templates" in doc}


def compare(doc, path):
    total, blocks, templates, rows, hashes, box = read_dump(path)
    check(total == doc["atom_count"] == rows["x"] == rows["v"], "global atom/vector count")
    check(blocks == [(b["template"], b["copies"]) for b in doc["blocks"]], "molecule order")
    check(sum(c for _,c in blocks) == doc["molecule_count"], "molecule count")
    check(templates.keys() == doc["template_details"].keys(), "molecule templates")
    end = 0
    for b in doc["blocks"]:
        first = end + 1
        end += b["copies"] * len(templates[b["template"]]["atoms"])
        check(b["atom_numbers"] == ([first,end] if end >= first else None), "expanded atom range")
    check(end == total, "expanded atom count")
    gro = doc["gro"]
    check(gro["position_f64le_sha256"] == hashes["x"].hexdigest(), "position fingerprint")
    if gro["velocities"]:
        check(gro["velocity_f64le_sha256"] == hashes["v"].hexdigest(), "velocity fingerprint")
    ax,by,cz = gro["cell_diagonal_nm"]
    bx,cx,cy = gro["cell_bx_cx_cy_nm"]
    for a,b in zip([[ax,0,0],[bx,by,0],[cx,cy,cz]],box,strict=True):
        for value,token in zip(a,b,strict=True):
            printed(value,token,"cell")
    results = {n:check_template(n,t,templates[n],doc) for n,t in doc["template_details"].items()}
    return {"atom_count":total, "molecule_count":doc["molecule_count"], "position_components":3*rows["x"],
            "input_velocity_components":3*rows["v"] if gro["velocities"] else 0, "templates":results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inspect_json", type=Path)
    parser.add_argument("gmx_dump", type=Path)
    args = parser.parse_args()
    summary = compare(json.loads(args.inspect_json.read_text(encoding="utf-8-sig")), args.gmx_dump)
    print(json.dumps(summary, indent=2, allow_nan=False))
