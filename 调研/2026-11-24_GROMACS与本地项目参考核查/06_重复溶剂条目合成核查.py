import ast
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

folder = Path(sys.argv[1])
out_json = Path(sys.argv[2])
source = Path(r"D:\YDW\Trae_Gromacs\source\gui\embedded_scripts.py")
sample = Path(r"E:\YDW\Trae_gromacs_data\003_sa02\evap_100.gro")
tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
embedded = None
for node in tree.body:
    if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "DELETE_SOLVENT_SCRIPT" for x in node.targets):
        embedded = ast.literal_eval(node.value)
        break
if embedded is None:
    raise RuntimeError("embedded deletion script not found")
namespace = {"__name__": "synthetic_fixture_only"}
exec(compile(embedded, str(source) + ":DELETE_SOLVENT_SCRIPT", "exec"), namespace)

def gro_line(resid, residue, atom, atomid, z):
    return f"{resid:5d}{residue:<5}{atom:>5}{atomid:5d}{1.0:8.3f}{1.0:8.3f}{z:8.3f}\n"

in_gro = folder / "synthetic_input.gro"
in_top = folder / "synthetic_input.top"
out_gro = folder / "synthetic_output.gro"
out_top = folder / "synthetic_output.top"
in_gro.write_text("synthetic only\n    4\n" +
    gro_line(1, "CF", "C", 1, 1.0) +
    gro_line(2, "CF", "C", 2, 2.0) +
    gro_line(3, "L8B", "X", 3, 3.0) +
    gro_line(4, "CF", "C", 4, 9.0) +
    "   10.00000   10.00000   10.00000\n", encoding="utf-8")
in_top.write_text("[ molecules ]\nCF 2\nL8B 1\nCF 1\n", encoding="utf-8")
namespace["delete_solvent_molecules"](str(in_gro), str(out_gro), "CF", 1, 1, "z_top")
namespace["update_topology"](str(in_top), str(out_top), "CF", 1, "z_top")
gro_lines = out_gro.read_text(encoding="utf-8").splitlines()
n = int(gro_lines[1])
gro_order = [line[5:10].strip() for line in gro_lines[2:2+n]]
top_order = []
for line in out_top.read_text(encoding="utf-8").splitlines():
    fields = line.split(";", 1)[0].split()
    if len(fields) == 2 and fields[1].isdigit():
        top_order.extend([fields[0]] * int(fields[1]))

group_sizes = []
group_block = Counter()
last_key = None
size = 0
block = None
with sample.open("r", encoding="utf-8") as f:
    f.readline()
    total = int(f.readline().strip())
    for index in range(total):
        line = f.readline()
        key = line[:10].strip()
        residue = line[5:10].strip()
        current_block = 1 if 31280 <= index < 43780 else (2 if index >= 83023 else None)
        if key != last_key:
            if block is not None:
                group_sizes.append(size)
                group_block[block] += 1
            size = 0
            block = current_block if residue == "CF" else None
            last_key = key
        if block is not None:
            size += 1
    if block is not None:
        group_sizes.append(size)
        group_block[block] += 1

result = {
  "scope": "Synthetic fixture runs existing embedded Python functions in isolated E-drive directory; sample GRO is read-only.",
  "source_path": str(source),
  "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
  "synthetic": {
    "initial_gro_and_top": ["CF", "CF", "L8B", "CF"],
    "selected_for_z_top": "last CF, z=9",
    "result_gro_order": gro_order,
    "result_top_order": top_order,
    "counts_equal": len(gro_order) == len(top_order),
    "orders_equal": gro_order == top_order,
    "output_top": out_top.read_text(encoding="utf-8"),
  },
  "actual_gro_grouping": {
    "file": str(sample),
    "solvent_groups": len(group_sizes),
    "groups_by_top_block": dict(group_block),
    "atoms_per_group_distribution": dict(sorted(Counter(group_sizes).items())),
  }
}
out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))