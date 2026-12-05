"""Restart neutral molecular trajectories through full-precision GRO and test time reversal."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

from verify_bonded import sha


def restart_frame(source, dest, frame, reverse=False):
    lines = source.read_text(encoding="ascii").splitlines()
    rows = []
    for label, xyz, velocity in zip(lines[2:-1], frame["positions_nm"], frame["velocities_nm_ps"], strict=True):
        values = [*xyz, *(-v if reverse else v for v in velocity)]
        # These short trajectories fit GRO's integer field; retain enough decimal places
        # for an exact binary64 round trip of every component in this fixture.
        fields = [f"{x:30.{25 if i < 3 else 26}f}" for i, x in enumerate(values)]
        if any(len(s) != 30 or float(s) != x for s, x in zip(fields, values)):
            raise ValueError("GRO conversion would change a state component")
        rows.append(label[:20] + "".join(fields))
    dest.write_text("\n".join([lines[0], lines[1], *rows, lines[-1], ""]), encoding="ascii")


def run_case(binary, fixture, destination, backend):
    def trajectory(gro, steps, stride):
        cmd = [binary, "molecular-nve", backend, "--gro", gro, "--top", fixture / "system.top",
               "--cutoff", "1", "--modifier", "force-switch", "--switch", "0.8",
               "--dt", "0.001", "--steps", str(steps), "--stride", str(stride)]
        process = subprocess.run(cmd, check=True, capture_output=True, text=True)
        frames = [json.loads(line) for line in process.stdout.splitlines()]
        expected_steps = sorted(set(range(0, steps + 1, stride)) | {steps})
        if [f["step"] for f in frames] != expected_steps:
            raise ValueError("incomplete or unexpected step sequence")
        return frames

    source = fixture / "frame.gro"
    full = trajectory(source, 64, 1)
    if full[0]["positions_nm"][7][0] <= 0 or full[-1]["positions_nm"][7][0] >= 0:
        raise ValueError("expected unwrapped crossing of the x face")

    # Choose a split off the output stride, after the crossing. A restarted run
    # starts its step/time counter at zero but must reproduce all physical fields.
    split = 35
    middle = trajectory(source, split, 6)[-1]
    handoff = destination / f"{backend}-continue.gro"
    restart_frame(source, handoff, middle)
    tail = trajectory(handoff, 64 - split, 1)
    for i, frame in enumerate(tail):
        for key, value in frame.items():
            if key not in ("step", "time_ps") and value != full[split+i][key]:
                raise ValueError(f"{backend}: {key} changed after restart at {i}")

    back = destination / f"{backend}-reverse.gro"
    restart_frame(source, back, full[-1], reverse=True)
    reverse = trajectory(back, 64, 9)[-1]
    errors = {}
    for key, sign in (("positions_nm", 1), ("velocities_nm_ps", -1)):
        errors[key] = max(abs(a-sign*b) for vv, ww in zip(reverse[key], full[0][key], strict=True)
                          for a, b in zip(vv, ww, strict=True))
        if not math.isfinite(errors[key]) or errors[key] > 1e-11:
            raise ValueError(f"{backend}: reversal {errors}")
    return {"backend": backend, "split_step": split, "matching_restart_frames": len(tail),
            "reversal_max_abs": errors, "handoff_sha256": sha(handoff)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--temp-root", required=True, type=Path)
    args = parser.parse_args()
    root = Path(tempfile.mkdtemp(prefix="molecular-restart-", dir=args.temp_root.resolve()))
    binary = args.binary.resolve(strict=True)
    fixture = Path(__file__).parent / "fixtures/molecular-nve/generated-skew"
    cases = [run_case(binary, fixture, root, backend) for backend in ("cpu", "oracle")]
    print(json.dumps({"binary_sha256": sha(binary), "run": str(root), "cases": cases, "passed": True},
                     indent=2, allow_nan=False))
