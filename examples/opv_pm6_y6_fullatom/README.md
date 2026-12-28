# Full-Atom Explicit-Alkyl PM6:Y6 + CHCl$_3$ OPV Thin-Film Kit

Self-contained, MIT-licensed all-atom benchmark kit shipped with **DynaMol** (can also be scaffolded into any empty working folder via `dynamol init my_opv --kit opv-fullatom` when running from the repository or extracted release archive).

## System Composition

| Component | Residue | Molecules | Atoms / Mol | Total Atoms | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| PM6-alkyl donor | `PM6` | 24 | 54 | 1,296 | BDT-2F conjugated core + 2 explicit-H branched `sp3` 2-ethylbutyl side chains |
| Y6-alkyl acceptor | `Y6` | 24 | 59 | 1,416 | BTP-4F fused A-DA'D-A core + 2 explicit-H branched `sp3` N-alkyl side chains |
| Chloroform solvent | `CF` | 160 | 5 | 800 | OPLS-AA 5-site neutral CHCl$_3$ solvent bath |
| **Total** | — | **208** | — | **3,512** | Box `10.80 × 5.40 × 10.40 nm`, min intermolecular contact `0.323 nm` |

Because every alkyl carbon is explicitly hydrogenated (`tot_deg = 4`), this kit directly exercises DynaMol's `[FL-008]` conjugated-core $\pi$-system isolation inside `FmoSlaterKoster` alongside GROMACS `index.ndx` (`[ Donor ]`, `[ Acceptor ]`, `[ Solvent ]`, `[ ActiveLayer ]`) group selection.

## Files Included

- `wet_film.gro` — Initial wet thin-film coordinates (`3,512` atoms in `10.80 × 5.40 × 10.40 nm` slab with top headspace above `z = 5.6 nm`).
- `system.top` + `ff/{pm6_alkyl.itp, y6_alkyl.itp, chcl3.itp}` — Self-contained OPLS-AA force field and molecular topologies (`0.0000 e` total net charge).
- `index.ndx` — Standard GROMACS index groups (`Donor`, `Acceptor`, `Solvent`, `ActiveLayer`) consumed by `dynamol transport --ndx`.

## One-Command Reproduction

### 1. Declarative CLI Workflow (Zero Python Required)

```bash
dynamol workflow examples/workflow_binary_opv.json
```

### 2. Full Benchmark Script (EM → In-Situ CHCl$_3$ Evaporation → 2D Anisotropic-XY Anneal → FMO KPM-TLT & Bipolar ToF kMC)

```bash
python verification/run_opv_fullatom_benchmark.py --device auto
```

### 3. 5-Line Object-Oriented Python SDK

```python
from dynamol import Simulation, EvaporationProtocol, OPVTransportPipeline

sim = Simulation("examples/opv_pm6_y6_fullatom/wet_film.gro", "examples/opv_pm6_y6_fullatom/system.top", device="auto", fast=True)
stages = sim.evaporate(EvaporationProtocol(evap_z_nm=5.6, evap_template="CF", evap_steps=1500, anneal_steps=600))
report = OPVTransportPipeline(stages["evap"].top_out, ndx="examples/opv_pm6_y6_fullatom/index.ndx", donor_group="Donor", acceptor_group="Acceptor").run(stages["anneal"].traj_out)
print(report.summary())
```

By default, intermediate files and trajectories are written cleanly to `./dynamol_run/` (customize via `Simulation(..., work_dir="my_opv_out")`). Note that `evap_steps=1500` (`1.5 ps`) is an accelerated regression/demo protocol; for quantitative experimental mobility comparisons, extend evaporation/annealing to multi-nanosecond timescales (`--dt 0.004 --hmr 3.0 --lincs`) and optionally supply first-principles `CalChem` / DFT transfer integrals (`--qc-couplings`).
