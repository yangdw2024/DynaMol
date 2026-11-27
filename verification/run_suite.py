"""Execute the current M0 contract and retain each command's real output.

Candidate reference studies are diagnostic. The frozen G1 and open ledger
remain acceptance inputs, so the current candidate must return a failure.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

from fixtures import ROOT, RUNS, executable


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    def invalid_constant(value):
        raise ValueError(f"nonfinite JSON value {value}")
    return json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=invalid_constant)


def command_result(run, name, command, env=None):
    stdout = run / f"{name}.stdout"
    stderr = run / f"{name}.stderr"
    row = {"name": name, "command": list(map(str, command)),
           "stdout": str(stdout), "stderr": str(stderr)}
    print(f"RUN {name}", flush=True)
    try:
        with stdout.open("w", encoding="utf-8") as out, stderr.open("w", encoding="utf-8") as err:
            process = subprocess.run(command, cwd=ROOT, env=env, stdout=out, stderr=err)
        row.update(exit_code=process.returncode,
                   status="PASS" if process.returncode == 0 else "FAIL")
    except OSError as error:
        row.update(exit_code=None, status="BLOCKED", error=str(error))
    return row


def validate_report(row, kind):
    try:
        payload = load_json(Path(row["stdout"]))
        if kind == "g1":
            valid = (len(payload) == 3 and all(item["passed"] is True for item in payload))
        elif kind == "g2":
            valid = (len(payload["cases"]) == 6 and
                     all(item["within_limits"] is True for item in payload["cases"]))
        else:
            valid = payload["passed"] is True
        row["reported_passed"] = valid
        if not valid:
            row["status"] = "FAIL"
    except (OSError, ValueError, TypeError, KeyError) as error:
        row.update(status="FAIL", report_error=str(error))


def open_ledger_entries():
    entries = []
    table_rows = 0
    for line in (ROOT / "FAILURE_LEDGER.md").read_text(encoding="utf-8-sig").splitlines():
        if not re.match(r"^\|\s*`FL-\d+`", line):
            continue
        fields = [field.strip().strip("`") for field in line.split("|")[1:-1]]
        if len(fields) != 7:
            raise ValueError("invalid failure-ledger index row")
        table_rows += 1
        if fields[-1] == "OPEN":
            entries.append({"id": fields[0], "module": fields[2], "summary": fields[3]})
    if not table_rows:
        raise ValueError("failure-ledger index has no entries")
    return entries


def source_manifest():
    files = [ROOT / name for name in ("Cargo.toml", "Cargo.lock", "AGENTS.md",
                                     "PHYSICS_SPEC.md", "ACCEPTANCE_CRITERIA.md", "FAILURE_LEDGER.md")]
    for directory in ("crates", "verification", "scripts", ".cargo"):
        files.extend(path for path in (ROOT / directory).rglob("*")
                     if path.is_file() and "__pycache__" not in path.parts)
    return {str(path.relative_to(ROOT)): sha256(path) for path in sorted(files)}


def linux_path(path):
    path = Path(path).resolve()
    drive, rest = os.path.splitdrive(str(path))
    if len(drive) != 2 or drive[1] != ":":
        raise ValueError(f"cannot map Windows path {path}")
    rest = rest.replace("\\", "/")
    return f"/mnt/{drive[0].lower()}{rest}"


def gromacs_command(args, backend):
    if os.name == "nt" and not args.gmx.lower().endswith(".exe"):
        root = linux_path(ROOT)
        gmx = args.gmx if args.gmx.startswith("/") else linux_path(args.gmx)
        environment = {
            "CARGO_TARGET_DIR": root + "/.cache/cargo_target",
            "TMPDIR": root + "/.cache/tmp", "TEMP": root + "/.cache/tmp",
            "TMP": root + "/.cache/tmp", "CUDA_CACHE_PATH": root + "/.cache/nv_compute",
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8",
            "DYNAMOL_EXECUTABLE": linux_path(executable()),
        }
        return ["wsl.exe", "-d", args.wsl_distro, "--cd", root, "--exec", "env",
                *(f"{key}={value}" for key, value in environment.items()), "python3", "-B",
                "verification/compare_gromacs.py", "--gmx", gmx, "--backend", backend]
    return [sys.executable, "-B", "verification/compare_gromacs.py",
            "--gmx", args.gmx, "--backend", backend]


def main(args):
    target = Path(os.environ.get("CARGO_TARGET_DIR", "")).resolve()
    if target != ROOT / ".cache/cargo_target":
        raise ValueError("load scripts/enter-build.ps1 before verification")
    for key in ("TEMP", "TMP", "CUDA_CACHE_PATH"):
        value = Path(os.environ.get(key, "")).resolve()
        value.relative_to(ROOT / ".cache")
    RUNS.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="m0-suite-", dir=RUNS))
    report = {"stage": "M0", "started_utc": datetime.now(timezone.utc).isoformat(),
              "run": str(run), "source_sha256": source_manifest(), "checks": [], "diagnostics": [],
              "storage_scope": "C: USN intervals retained; known artifact names checked; no process attribution"}
    report["git_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    report_path = run / "report.json"
    child_env = os.environ.copy()
    child_env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")

    def save():
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                               encoding="utf-8")

    powershell = shutil.which("pwsh") or shutil.which("powershell")
    storage_anchor = None
    storage_journal = None
    if os.name == "nt":
        header = subprocess.run(["fsutil", "usn", "queryjournal", "C:"], capture_output=True,
                                text=True, errors="replace")
        (run / "usn-start.txt").write_text(header.stdout + header.stderr, encoding="utf-8")
        journal = re.search(r"(?m)^Usn Journal ID\s*:\s*(0x[0-9a-fA-F]+)", header.stdout)
        start = re.search(r"(?m)^Next Usn\s*:\s*(0x[0-9a-fA-F]+)", header.stdout)
        if header.returncode == 0 and journal and start:
            storage_journal, storage_anchor = journal[1], start[1]
        else:
            report["checks"].append({"name": "storage_baseline", "status": "BLOCKED",
                                     "error": "C: USN interval unavailable"})

    def storage_slice(name):
        nonlocal storage_anchor
        if storage_anchor is None:
            return
        row = command_result(run, f"storage-{name}",
                             [powershell, "-NoProfile", "-File", "verification/check-storage.ps1",
                              "-StartUsn", storage_anchor, "-JournalId", storage_journal,
                              "-EvidenceCsv", str(run / f"storage-{name}.usn.csv")], child_env)
        try:
            data = load_json(Path(row["stdout"]))
            if data["other_matches"]:
                row["status"] = "FAIL"
            storage_anchor = hex(data["end_usn"])
        except (OSError, ValueError, KeyError) as error:
            row.update(status="BLOCKED", report_error=str(error))
            storage_anchor = None
        report["checks"].append(row)

    def check(name, command, kind=None, diagnostic=False):
        row = command_result(run, name, command, child_env)
        if kind:
            validate_report(row, kind)
        report["diagnostics" if diagnostic else "checks"].append(row)
        storage_slice(name)
        save()
        print(f"{row['status']} {name}", flush=True)
        return row

    build = check("build", ["cargo", "build", "--workspace", "--release", "--locked", "--offline"])
    check("rust-tests", ["cargo", "test", "--workspace", "--release", "--locked", "--offline", "--", "--nocapture"])
    check("clippy", ["cargo", "clippy", "--workspace", "--release", "--all-targets", "--locked", "--offline", "--", "-D", "warnings"])
    check("format", ["cargo", "fmt", "--all", "--", "--check"])
    check("python-tests", [sys.executable, "-B", "-m", "unittest", "discover",
                           "-s", "verification/tests", "-p", "test_*.py"])
    if os.name == "nt" and powershell:
        check("cuda-smoke", [powershell, "-NoProfile", "-File", "verification/cuda-smoke/run.ps1"])
    else:
        report["checks"].append({"name": "cuda-smoke", "status": "BLOCKED",
                                 "error": "this entry point needs the Windows CUDA smoke script"})
    if build["status"] == "PASS":
        report["executable_sha256"] = sha256(executable())
        check("g1-original", [sys.executable, "-B", "verification/verify_l1.py"], "g1")
        check("analytical-reference", [sys.executable, "-B", "verification/check_lj_reference.py"], "passed")
        check("fd-proposal", [sys.executable, "-B", "verification/study_fd_reference.py"], diagnostic=True)
        check("fd-bound", [sys.executable, "-B", "verification/bound_fd_reference.py"], diagnostic=True)
        for backend in ("cpu", "oracle"):
            check("g2-" + backend, gromacs_command(args, backend), "g2")
        g3 = check("g3", [sys.executable, "-B", "verification/verify_nve.py", str(args.initial)], "passed")
        if g3["status"] == "PASS":
            check("g3-frame-replay", [sys.executable, "-B", "verification/check_nve_frames.py",
                                      g3["stdout"], str(args.initial)])
    else:
        report["checks"].append({"name": "physics", "status": "BLOCKED", "error": "build failed"})
    try:
        entries = open_ledger_entries()
        report["checks"].append({"name": "failure-ledger", "status": "BLOCKED" if entries else "PASS",
                                 "open_entries": entries})
    except (OSError, ValueError) as error:
        report["checks"].append({"name": "failure-ledger", "status": "BLOCKED", "error": str(error)})
    final_manifest = source_manifest()
    report["checks"].append({"name": "source-stability",
                             "status": "PASS" if final_manifest == report["source_sha256"] else "FAIL"})
    statuses = {row["status"] for row in report["checks"]}
    if "FAIL" in statuses:
        report["status"] = "FAIL"
    elif "BLOCKED" in statuses:
        report["status"] = "BLOCKED"
    else:
        report["status"] = "PASS"
    report["passed"] = report["status"] == "PASS"
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save()
    print(json.dumps({"report": str(report_path), "status": report["status"],
                      "checks": [{"name": row["name"], "status": row["status"]}
                                 for row in report["checks"]]}, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gmx", default=str(ROOT / ".cache/gromacs-2026.3-double/build/bin/gmx_d"))
    parser.add_argument("--wsl-distro", default="Ubuntu")
    parser.add_argument("--initial", type=Path, default=ROOT / ".cache/runs/g3-equil-01")
    raise SystemExit(main(parser.parse_args()))
