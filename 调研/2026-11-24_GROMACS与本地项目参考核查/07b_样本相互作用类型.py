import json
import re
import sys
from collections import Counter
from pathlib import Path

root = Path(r"E:\YDW\Trae_gromacs_data\003_sa02")
column = {"bonds": 2, "pairs": 2, "angles": 3, "dihedrals": 4, "constraints": 2}
result = {}
for name in ("PM6-5.itp", "L8B.itp", "DIO.itp", "CF.itp"):
    section = ""
    counts = {}
    for line in (root / name).read_text(encoding="utf-8").splitlines():
        clean = line.split(";", 1)[0].strip()
        match = re.match(r"^\[\s*([^\]]+)\s*\]$", clean)
        if match:
            section = match.group(1).strip().lower()
            continue
        fields = clean.split()
        if section in column and fields and fields[0].isdigit():
            pos = column[section]
            if len(fields) > pos:
                counts.setdefault(section, Counter())[fields[pos]] += 1
    result[name] = {section: dict(sorted(c.items())) for section, c in counts.items()}
result = {"scope": "Counts listed GROMACS function-type identifiers; does not validate the physical force field.", "files": result}
Path(sys.argv[1]).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))