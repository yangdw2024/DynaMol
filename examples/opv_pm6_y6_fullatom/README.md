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

By default, intermediate files and trajectories are written cleanly to `./dynamol_run/` (customize via `Simulation(..., work_dir="my_opv_out")`).

> **Scope & Honesty Notice**: The 54-atom `PM6` and 59-atom `Y6` residues in this kit are **simplified explicit-H conjugated-core fragments** with truncated branched alkyl tails—they are **not** full-length PM6 polymers or real 187-atom Y6 (`C82H86F4N8O2S5`) molecules. Likewise, the companion ternary demo (`verification/run_opv_binary_vs_ternary_benchmark.py`) builds its `L8B` proxy by perturbing partial charges on 4 atoms (`C11`/`C12` `+0.02 e`, `F1`/`F2` `-0.02 e`) of the same 59-atom `Y6` fragment rather than modeling a real 2-butyloctyl L8-BO molecule. The default `evap_steps=1500` (`1.5 ps`) evaporation protocol and pre-segregated initial slab coordinates serve as a fast workflow/regression demonstration only and **cannot** support experimental carrier mobility or recombination-suppression conclusions. For quantitative device studies, replace these fragments with full chemical structures, run multi-nanosecond equilibrium trajectories (`--dt 0.004 --hmr 3.0 --lincs`), and supply first-principles `CalChem` / DFT transfer integrals (`--qc-couplings`).
