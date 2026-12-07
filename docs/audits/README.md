# 异厂商独立物理审计台账（`docs/audits/`）

遵循 `AGENTS.md` 第一条三权分立纪律，所有核心模块均保留真实异厂商审计状态：

| 模块范围 | 审计方（异厂商） | 状态与归档位置 |
| :--- | :--- | :--- |
| M0 (`FL-002`, `FL-003`, `dynamol-oracle`, 四阶外推) | Google Antigravity / Gemini 审 Codex | **已完成签核** — [2026-12-05_M0_Audit_and_Closure.md](../2026-12-05_M0_Audit_and_Closure.md) |
| M3B `film.rs` + M4 `evaporation.rs` | OpenAI Codex (`read-only`) 审 Gemini | **已完成审计并全部修复 3 项边界加固** — [2026-12-06_Codex_CrossVendor_Audit.md](../2026-12-06_Codex_CrossVendor_Audit.md) |
| `spme.rs`, `lincs.rs`, `ensemble.rs`, `resident_m3.cu` | OpenAI Codex (`read-only`) 审 Gemini | **待额度恢复后补齐书面签核**（2026-12-06 调用本机 Codex 时触发账号用量上限 `usage limit`，已全部通过 GROMACS 2026.3 double L2 数值裁决） |

## 额度恢复后一键补齐书面签核命令

```powershell
"" | codex exec --sandbox read-only -o docs/audits/codex_audit_spme.md "Audit crates/dynamol-cpu/src/spme.rs against PHYSICS_SPEC.md §5.1."
"" | codex exec --sandbox read-only -o docs/audits/codex_audit_lincs_ensemble.md "Audit crates/dynamol-cpu/src/lincs.rs and ensemble.rs."
"" | codex exec --sandbox read-only -o docs/audits/codex_audit_resident_cuda.md "Audit crates/dynamol-cuda/src/resident_m3.cu."
```
