# Full-Atom Explicit-Alkyl PM6:Y6 + CHCl$_3$ OPV Thin-Film Kit

Self-contained, MIT-licensed all-atom benchmark kit shipped with **DynaMol v1.20.0**.

## System Composition

| Component | Residue | Molecules | Atoms / Mol | Total Atoms | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| PM6-alkyl donor | `PM6` | 24 | 54 | 1296 | BDT-2F conjugated core + 2 explicit-H branched `sp3` 2-ethylbutyl side chains |
| Y6-alkyl acceptor | `Y6` | 24 | 59 | 1416 | BTP-4F fused A-DA'D-A core + 2 explicit-H branched `sp3` N-alkyl side chains |
| Chloroform solvent | `CF` | 160 | 5 | 800 | OPLS-AA 5-site neutral CHCl$_3$ solvent bath |
| **Total** | — | **208** | — | **3,512** | Box `10.80 × 5.40 × 10.40 nm`, min intermolecular contact `0.323 nm` |

Because every alkyl carbon is explicitly hydrogenated (`tot_deg = 4`), this kit directly exercises DynaMol's `[FL-008]` conjugated-core π-system isolation inside `FmoSlaterKoster` alongside GROMACS `index.ndx` (`[ Donor ]`, `[ Acceptor ]`, `[ Solvent ]`, `[ ActiveLayer ]`) group selection.

## One-Command Reproduction

```bash
# CLI + Python SDK full pipeline (EM -> In-situ CHCl3 evaporation -> 2D Anisotropic-XY anneal -> FMO KPM-TLT & bipolar ToF kMC)
python verification/run_opv_fullatom_benchmark.py --device auto
```

Or directly via the high-level Python SDK:

```python
from dynamol import Simulation, EvaporationProtocol, OPVTransportPipeline

sim = Simulation("examples/opv_pm6_y6_fullatom/wet_film.gro", "examples/opv_pm6_y6_fullatom/system.top", device="auto", fast=True)
stages = sim.evaporate(EvaporationProtocol(evap_z_nm=5.6, evap_template="CF", evap_steps=1500, anneal_steps=600))
report = OPVTransportPipeline(stages["evap"].top_out, ndx="examples/opv_pm6_y6_fullatom/index.ndx", donor_group="Donor", acceptor_group="Acceptor").run(stages["anneal"].traj_out)
print(report.summary())
```
