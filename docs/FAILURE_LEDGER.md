# 科学计算阻塞记录

[根目录失败账本](../FAILURE_LEDGER.md) 保存问题正文、状态与复现路径。当前 M0-G1 的真实条目为 FL-002 和 FL-003。


- **FL-004 (RESOLVED)**：M3 Ewald 参考拓扑未产生预期 Coulomb-14；已于 2026-12-05 修复并固化回归夹具，详见 [`../FAILURE_LEDGER.md`](../FAILURE_LEDGER.md)。当前所有账本条目 `OPEN = 0`。
- **FL-005 (RESOLVED)**：v1.13.0 `--polarizable`（`crates/dynamol-cli/src/morphology.rs::compute_polarizable_site_energies`）在 OPV `Binary` 体系上初版出现 `sigma_e_pol_ev > sigma_e_static_ev`；经独立只读物理审计官定位 5 项根因（单 COM 折叠+`n_h.min(60)` 截断丢弃 85% 聚合物极化率、Clausius–Mossotti 误用去极化 `dot/eq2`、双次除 `eps_loc`、缺失外球 Born 连续介质修正）。已重构为亚分子极化分段（~15 重原子/段，100% 极化率守恒）+ 分布式过剩电荷场 Thole SCF + 裸极化率 Clausius–Mossotti $\varepsilon_{\text{loc}}$ + 外球 Born 连续项，在 `Binary` + `BT1..BT4` 全部 5 体系上实测 $\sigma_E$ 下降 34%–43%（如 `Binary: 65.4 -> 40.4 meV`，`BT3: 61.6 -> 35.5 meV`），并固化为 `verification/verify_v1_13_0_features.py` 永久回归测试。当前所有账本条目 `OPEN = 0`。
