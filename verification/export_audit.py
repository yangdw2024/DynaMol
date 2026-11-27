"""Export source-bound M0 review material for an independent physics auditor."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

from fixtures import ROOT, RUNS
from run_suite import source_manifest


def main(report_path):
    report_path = report_path.resolve(strict=True)
    report_path.relative_to(RUNS)
    suite = json.loads(report_path.read_text(encoding="utf-8-sig"))
    if suite.get("stage") != "M0":
        raise ValueError("expected a real M0 suite report")
    manifest = source_manifest()
    if manifest != suite["source_sha256"]:
        changed = sorted(name for name in manifest.keys() | suite["source_sha256"].keys()
                         if manifest.get(name) != suite["source_sha256"].get(name))
        raise ValueError(f"source changed after measurements: {changed}")
    directory = Path(tempfile.mkdtemp(prefix="m0-audit-", dir=RUNS))
    source_paths = [ROOT / name for name in manifest]
    measurements = {"suite.json": hashlib.sha256(report_path.read_bytes()).hexdigest()}
    evidence_paths = []
    for row in suite["checks"] + suite["diagnostics"]:
        for field in ("stdout", "stderr"):
            path = Path(row[field]) if field in row else None
            if path is not None:
                path = path.resolve(strict=True)
                path.relative_to(report_path.parent)
                evidence_paths.append((path, f"{row['name']}.{field}"))
        if row["name"].startswith("storage-"):
            path = report_path.parent / (row["name"] + ".usn.csv")
            if path.is_file():
                evidence_paths.append((path, path.name))
    for path, name in evidence_paths:
        measurements[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if head != suite["git_head"]:
        raise ValueError("Git HEAD changed after measurements")
    request = {
        "stage": "M0", "git_head": head, "suite_report": str(report_path.resolve()),
        "suite_status": suite["status"], "source_sha256": manifest,
        "measurement_sha256": measurements,
        "purpose": "independent derivation and source review, retain blocking findings",
        "required_review": [
            "Derive LJ force from the potential and check the sign and magnitude at r=sigma.",
            "Audit triclinic images, cutoff edges, switch polynomials and pair virial conventions.",
            "Audit FL-003 squared-distance evaluation and residual correlated-error risk.",
            "Audit FL-002 finite-step truncation and binary64 total-energy quantization evidence.",
            "Derive the extrapolated force error bound from absolute Taylor remainder bounds.",
            "Check fixed-image and fixed-polynomial assumptions for all frozen G1 stencils.",
            "Assess the proposed acceptance-method amendment and specify unresolved conditions.",
        ],
        "requested_response": {
            "provider": "actual provider", "model": "actual model and version",
            "source_manifest_verified": "state what was actually inspected",
            "derivations": "equations, units, boundary and limiting cases",
            "blocking_findings": "list each issue with evidence and a minimal counterexample",
            "fl002_recommendation": "accept / reject / needs-more-evidence with reasons",
            "fl003_recommendation": "accept / reject / needs-more-evidence with reasons",
        },
        "acceptance_state": "current frozen G1 and OPEN ledger remain authoritative",
    }
    request_path = directory / "request.json"
    request_path.write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
    archive = directory / "m0-audit.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
        output.write(request_path, "request.json")
        output.write(report_path, "measurements/suite.json")
        for path in source_paths:
            output.write(path, "source/" + path.relative_to(ROOT).as_posix())
        for path, name in evidence_paths:
            output.write(path, f"measurements/{name}")
    with zipfile.ZipFile(archive) as check:
        if check.testzip() is not None:
            raise ValueError("review archive CRC failure")
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    (directory / "SHA256.txt").write_text(f"{checksum}  {archive.name}\n", encoding="utf-8")
    print(json.dumps({"request": str(request_path), "archive": str(archive), "sha256": checksum}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite_report", type=Path)
    main(parser.parse_args().suite_report)
