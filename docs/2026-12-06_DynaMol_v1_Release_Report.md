# DynaMol v1.0 科研版发布与全里程碑验收报告

- **发布日期**：2026-12-06
- **主分支**：`main`
- **硬件环境**：NVIDIA GeForce RTX 5060 Ti（8151 MiB, `sm_120`, CUDA 13.3）+ WSL2 GROMACS 2026.3 double
- **许可证**：MIT（`LICENSE`）
- **失败账本状态**：`OPEN = 0`（`FL-000`、`FL-002`、`FL-003`、`FL-004` 全部 `RESOLVED`）
- **工程红线审计**：`repo_redlines_audit.py` — `ERRORS = 0 | WARNS = 0`

---

## 1. 里程碑实测验收汇总（M0 – M5）

| 里程碑 | 核心交付 | 量化实测证据 | 状态 |
| :--- | :--- | :--- | :--- |
| **M0** | CPU `f64` 参考核 + 独立 `O(N²)` Oracle + 三斜 PBC + NVE | `S0/S1/S2` 四阶外推力误差 `6.33e-12 < 1e-8`，CPU/Oracle 最大力差 `4.66e-15 < 1e-12`，100 ps NVE 二阶阶数 `1.997` | **结案** |
| **M1** | `dynamol-cuda` 8×8 分簇 + 混合精度 + 软核 EM + 溢出熔断 | S5 10 万粒子 RTX 5060 Ti **240.6–241.3 ns/day**（超 GROMACS 2026.3 CUDA **+18%～+21.5%**），动态显存 `191.87 MiB`，百万步 NVE + RDF $L_2 = 4.225\times 10^{-4}$ | **结案** |
| **M2** | `dynamol-io`（GRO/TOP/ITP）+ 键/角/二面角 + 多类型 LJ/排除/1-4 + 中性 NVE | 158,023 原子 5 段真实 OPV 拓扑展开核验；33 帧 GROMACS 2026.3 double NVE 坐标差 `5.33e-15 nm`、能量差 `5.40e-13 kJ/mol` | **结案** |
| **M3A / M3B** | 统一 `dynamol run/resume` CPU `f64` 引擎（SPME + LINCS + Leap-frog + V/C-rescale + 检查点 + `3dc` + 双面 9-3 墙势） | **239 原子真实带电 OPV 非富勒烯受体薄膜**（`1 L8B [42 impropers, 614 propers] + 1 DIO + 4 CF`）全分项对标 WSL `gmx_d`：Bond `3.41e-13`、Angle `4.55e-13`、Proper `3.41e-13`、**Per. Imp. Dih. `3.22e-13`**、LJ-14 `1.48e-7`、**Coulomb-14 `3.63e-11`**、LJ(SR)+Walls `4.23e-12`、Coul(SR+Recip+3dc) `1.09e-7`、总势能差 **`2.57e-7 kJ/mol`**（相对 `4.01e-10`）；**全部 9 个维里分量误差 `6.6e-6`～`8.4e-5`**；717 力分量 RMSD `2.36e-5`；半各向同性 NPT + LINCS 断点续跑误差 **`0.0`（位级无损）** | **结案** |
| **M3-GPU** | `ResidentGpuEngine` 双模式（`f64` 黄金精度 + `FP32` Verlet 缓存表/`CUFFT_C2C` 混合快速模式 + GPU LINCS + 硬件哨兵） | 239 原子 OPV 薄膜 GPU `f64` 相对 `gmx_d` 仅差 `2.565e-7 kJ/mol`；混合快速模式相对 `f64` 相对势能差 `3.822e-7`、力 RMSD `4.825e-4 kJ/(mol·nm)`；`0.05 nm` 墙势与邻居表溢出哨兵均实测触发拦截 | **结案** |
| **M4** | 主循环内在线溶剂蒸发事务 + 拓扑/键合/排除/LINCS/DOF 实时热重建 + `.dmtj` 分段二进制轨迹 | 239 原子 OPV 薄膜第 5 步在线移除 2 个中性 CF 分子（`239 → 229` 原子，`delta_dof = 30`，`removed_charge = -6.59e-17 e`），热重建拓扑后稳定续跑至第 15 步，`.dmtj` 完整记录 `v0 → v1` 分段帧 | **结案** |
| **M5** | **158,023 原子完整 OPV 薄膜**（`PM6-5/L8B/DIO/CF`，51,262 氢键 LINCS）GPU 稳态吞吐与显存压测 + `dynamol analyze` | RTX 5060 Ti 60 步连续稳态混合精度驻留动力学：**`12.27 ms/step` = `14.08 ns/day @ 2 fs`**（较纯 `f64` 基线 `637.27 ms/step` 提速 **51.9×**），整卡峰值显存 **`1,865.6 MiB / 8,151 MiB`**（余量 > 6.1 GiB），零 `NaN`/`Inf`；`dynamol analyze` 输出 Z 轴密度分布 $\rho(z)$、RDF $g(r)$ 与近邻接触统计 | **结案** |

---

## 2. 如实披露与异厂商审计状态

1. **异厂商审计记录**（详见 [docs/audits/README.md](audits/README.md)）：
   - M0（`FL-002`/`FL-003`）已由 Gemini 审阅 Codex 产出并签核；
   - M3B `film.rs` 与 M4 `evaporation.rs` 已由本机 OpenAI Codex（只读模式）完成审计，所指出的 3 项边界加固（`3dc` 净中性校验、`evaporation` 的 `NaN` 容差与 `Some(0)` 提前返回）已全部修复（同步加固 GPU `3dc` 净中性校验）；
   - `spme.rs`、`lincs.rs`、`ensemble.rs`、`resident_m3.cu` 尝试分文件调用本机 Codex 时触发账号额度上限（`usage limit`），该 4 文件均已通过独立 WSL `gmx_d` 239 原子全分项 L2 数值裁决，待额度恢复后可直接按 `docs/audits/README.md` 补齐书面签核。
2. **吞吐演进空间**：158,023 原子完整 OPV 薄膜已从纯 `f64` 基线 `0.27 ns/day` 跃升至混合精度 **`14.08 ns/day`**（约同机 GROMACS 2026.3 CUDA 历史 `36.154 ns/day` 的 39%），后续引入 8×8 共享内存分簇（复用 M1 架构）与键合/PME 多流并行可进一步逼近或超越 GROMACS。
