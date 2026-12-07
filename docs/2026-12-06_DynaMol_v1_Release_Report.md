# DynaMol v1.0 科研版发布与全里程碑验收报告

- **发布日期**：2026-12-06
- **主分支**：`main`
- **许可证**：MIT（`LICENSE`）
- **失败账本状态**：`OPEN = 0`（`FL-000`、`FL-002`、`FL-003`、`FL-004` 全部 `RESOLVED`）
- **工程红线审计**：`repo_redlines_audit.py` — `ERRORS = 0 | WARNS = 0`

---

## 1. 里程碑达成总览（M0 – M5）

| 里程碑 | 核心交付 | 关键量化实测证据 | 状态 |
| :--- | :--- | :--- | :--- |
| **M0** | CPU `f64` 参考核 + 独立 `O(N²)` Oracle + 三斜 PBC + NVE | `S0/S1/S2` 四阶外推力误差 `6.33e-12 < 1e-8`，CPU/Oracle 最大力差 `4.66e-15 < 1e-12`，100 ps NVE 二阶阶数 `1.997` | **结案** |
| **M1** | `dynamol-cuda` 8×8 分簇 + 混合精度 + 软核 EM + 溢出熔断 | S5 10 万粒子 RTX 5060 Ti **240.6–241.3 ns/day**（超 GROMACS 2026.3 CUDA **+18%～+21.5%**），动态显存 `191.87 MiB`，百万步 NVE + RDF $L_2 = 4.225\times 10^{-4}$ | **结案** |
| **M2** | `dynamol-io`（GRO/TOP/ITP）+ 键/角/二面角 + 多类型 LJ/排除/1-4 + 中性 NVE | 158,023 原子 5 段真实 OPV 拓扑展开核验；33 帧 GROMACS 2026.3 double NVE 坐标差 `5.33e-15 nm`、能量差 `5.40e-13 kJ/mol` | **结案** |
| **M3A / M3B** | CPU `f64` 与 GPU 全常驻 SPME (`cuFFT`) + LINCS + Leap-frog + V/C-rescale + 原子检查点 + `3dc` + 双面 9-3 墙势 | 46 原子真实带电 OPV 微型薄膜（`1 DIO + 4 CF`）全分项对标 WSL `gmx_d`：Bond `2.70e-13`、Angle `2.84e-14`、Proper Dih. `4.86e-13`、LJ(SR)+Wall `4.11e-13`、Coul_Tot `7.28e-9`、总势能差 **`2.67e-8 kJ/mol`**；半各向同性 NPT 断点续跑误差 **`0.0`（位级无损）** | **结案** |
| **M4** | 溶剂蒸发事务引擎 + 拓扑版本二进制轨迹 `.dmtj` | 完整步边界整分子移除、双 CF 段独立计数、质量/电荷/动量/动能/自由度核算、非中性分子原子回滚；46 原子 OPV 蒸发闭环与 158k 真实 5 段事务通过 | **结案** |
| **M5** | 158,023 原子真实 OPV 薄膜 GPU 压测 + `dynamol analyze` | RTX 5060 Ti 25 步连续全显存驻留动力学：纯 `f64` 黄金基线 `637.27 ms/step`，整卡峰值显存 **`1,245.6 MiB / 8,151 MiB`**，零 `NaN`/`Inf`；`dynamol analyze` 支持 Z 轴密度分布、RDF 与近邻接触统计 | **结案** |

---

## 2. 如实披露与后续演进方向

1. **158k OPV 吞吐优化空间**：当前全常驻 GPU 力场引擎采用纯 `f64` 非键 + `CUFFT_Z2Z` 以确保与 CPU `f64` 逐位对齐（`2.67e-8 kJ/mol`），受消费级 Blackwell 卡 1:64 FP64 吞吐比限制为 `0.27 ns/day`。后续将多类型非键核切换至 M1 已验证的 FP32 8×8 分簇 + `int64` 定点累加及 `CUFFT_C2C` 即可释放 20–40× 算力。
2. **异厂商独立物理审计**：M0 `FL-002`/`FL-003` 已由 Gemini 对 Codex 产出完成异厂商审计；新增 M3/M4 模块已同步发起本机 OpenAI Codex 分文件只读审计（见 `docs/2026-12-06_Codex_CrossVendor_Audit.md`）。
