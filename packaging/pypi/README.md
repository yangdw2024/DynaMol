# DynaMol (Python CLI Launcher & Multiscale OPV / ML-MM SDK)

Cross-platform CLI launcher and high-level OPV + hybrid `PME-ML/MM` Python SDK for **DynaMol** — a clean-room molecular dynamics (MD) engine written in **Rust + CUDA** for organic photovoltaic (OPV) thin-film equilibration, in-situ solvent evaporation, enhanced sampling (`REMD` / `REST2` / `HREX` / `REUS` → `WHAM` / `MBAR` / `WT-MetaD`), and scientific verification against GROMACS 2026.3.

- **Online Interactive Sandbox (Zero Install)**: <https://yangdw2024.github.io/DynaMol/demo.html>
- **Searchable User Manual (中文使用手册)**: <https://yangdw2024.github.io/DynaMol/manual.html>
- **Source & Releases**: <https://github.com/yangdw2024/DynaMol>

## Installation

```bash
pip install -U dynamol

# On PEP 668 externally-managed environments (Debian 12 / Ubuntu 24.04 / Homebrew macOS):
pipx install dynamol   # or: uv tool install dynamol
```

On first invocation, `dynamol` automatically detects whether an NVIDIA GPU is present, downloads the matching official prebuilt native archive (`-cuda` with bundled CUDA 12 runtime libraries on GPU hosts, or multi-core `-cpu` fallback on CPU-only/macOS hosts), verifies its `SHA-256` against `SHA256SUMS.txt` fail-closed, and caches it locally.

## 60-Second Zero-File Quickstart (Works in Any Empty Folder)

```bash
# 1. Diagnose CPU/CUDA environment & run built-in f64 force-field self-test
dynamol doctor

# 2. Run a complete zero-file MD + streaming trajectory CSV demo in ./dynamol_demo_output/
dynamol demo

# 3. Scaffold editable GROMACS input templates (.gro / .top / .mdp + README) into ./my_first_md/
dynamol init my_first_md
dynamol run --device auto --gro my_first_md/frame.gro --top my_first_md/system.top --mdp my_first_md/md.mdp --traj-out my_first_md/traj.xtc
```

## High-Level Python OPV Evaporation & Transport SDK

```python
from dynamol import Simulation, EvaporationProtocol, OPVTransportPipeline

sim = Simulation(
    "examples/opv_pm6_y6_fullatom/wet_film.gro",
    "examples/opv_pm6_y6_fullatom/system.top",
    work_dir="opv_run",
    device="auto",
    fast=True,
)
stages = sim.evaporate(EvaporationProtocol(evap_z_nm=5.6, evap_template="CF", evap_steps=1500, anneal_steps=600))
report = OPVTransportPipeline(
    stages["evap"].top_out,
    ndx="examples/opv_pm6_y6_fullatom/index.ndx",
    donor_group="Donor",
    acceptor_group="Acceptor",
).run(stages["anneal"].traj_out)
print(report.summary())
```

## Hybrid PME-ML/MM SDK (`PyTorch` / `ONNX` / `ONIOM` / `ASE`)

```python
import dynamol
from dynamol import DynaMolEngine, MLMMForceServer, PmeElectrostaticWrapper, TopologyElementMapper

print("DynaMol SDK:", dynamol.__version__)
```

Environment overrides:
- `DYNAMOL_BIN` (or `DYNAMOL_BINARY`): point to a custom local `dynamol` executable.
- `DYNAMOL_VARIANT=auto|cuda|cpu`: explicitly select CUDA vs CPU prebuilt binary variant.
