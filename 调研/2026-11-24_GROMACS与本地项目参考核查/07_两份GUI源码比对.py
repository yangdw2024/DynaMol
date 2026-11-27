import json
import sys
from pathlib import Path

roots = [Path(r"E:\YDW\GROMACS-GUI"), Path(r"E:\YDW\GROMACS-GUI-master")]
text_suffix = {".py", ".md", ".txt", ".json", ".yml", ".yaml", ".bat", ".ps1",
               ".ini", ".cfg", ".config", ".iss", ".sh", ".toml", ".xml", ".html",
               ".css", ".js", ".ts", ".ui", ".gitignore", ".gitattributes"}
excluded_dirs = {".git", "__pycache__", ".pytest_cache", ".ruff_cache"}
def files(root):
    found = {}
    for p in root.rglob("*"):
        if p.is_file() and not any(x in excluded_dirs for x in p.relative_to(root).parts):
            found[p.relative_to(root).as_posix()] = p
    return found
a, b = (files(p) for p in roots)
only_a, only_b = sorted(a.keys() - b.keys()), sorted(b.keys() - a.keys())
same_raw, eol_only, different = 0, 0, []
for name in sorted(a.keys() & b.keys()):
    x, y = a[name].read_bytes(), b[name].read_bytes()
    if x == y:
        same_raw += 1
    elif (a[name].suffix.lower() in text_suffix or a[name].name.lower() in text_suffix or a[name].name.lower() == "license") and b"\x00" not in x and b"\x00" not in y and x.replace(b"\r\n", b"\n") == y.replace(b"\r\n", b"\n"):
        eol_only += 1
    else:
        different.append(name)
result = {"method": "Read-only recursive file content comparison; excludes Git and common Python caches; CRLF/LF normalized only for recognized text files.",
          "gui_file_count": len(a), "master_file_count": len(b),
          "same_raw_count": same_raw, "line_endings_only_count": eol_only,
          "different_count": len(different), "different_files": different,
          "only_gui_count": len(only_a), "only_gui": only_a,
          "only_master_count": len(only_b), "only_master": only_b}
Path(sys.argv[1]).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))