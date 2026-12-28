# DynaMol 科学计算失败经验与回归账本（FAILURE_LEDGER.md）

> **维护规则**：根据 `AGENTS.md` 第三条，任何物理/数值验证连续失败 2 次触发熔断时，必须在此登记一条完整记录。**只追加、不删除**；已解决条目须关联永久回归测试路径，防止同类物理 Bug 在后续迭代中复发。

---

## 快速索引表

| 编号 | 日期 | 阶段/模块 | 问题摘要 | 熔断次数 | 永久回归测试 | 当前状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `FL-000` | 2026-11-25 | M0 / `dynamol-cpu` | *[示例条目]* 跨周期边界对力维里使用单原子坐标累加导致三斜盒压强偏差 | 2 | `verification/tests/single_point.rs` | `RESOLVED` |
| `FL-002` | 2026-11-25 | M0-G1 / 力中心差分 | 固定步长下的截断误差与 `f64` 总势能舍入下界量化 | 主动登记 | `verification/prove_s2_stencil.py`、`verification/verify_l1.py` | `RESOLVED` |
| `FL-003` | 2026-11-25 | M0-G1 / 后端绝对力差 | S2 强排斥对开平方倒幂舍入差修正为距离平方等价式 | 主动登记 | `verification/tests/single_point.rs`、`verification/check_lj_reference.py` | `RESOLVED` |
| `FL-004` | 2026-12-03 | M3 / 直接 Ewald 参考夹具 | 链拓扑未显式声明 `[ pairs ]` 导致 TPR `Coulomb-14 nr: 0` | 2 | `verification/fixtures/m3-ewald/chain-14/` | `RESOLVED` |
| `FL-005` | 2026-12-15 | v1.13.0 / `--polarizable` | 聚合物单 COM 折叠与极化率截断导致局域介电屏蔽方向反转 | 1 | `verification/verify_v1_13_0_features.py` | `RESOLVED` |
| `FL-006` | 2026-12-27 | v1.18.0 / `dynamol-cpu::simd_lj` | `rayon` 多线程先累加行和再回写反作用力导致强排斥对 1-ULP 结合律偏差 | 1 | `verification/check_lj_reference.py` (`S2_perturbed_731_switch`) | `RESOLVED` |
| `FL-007` | 2026-12-27 | v1.18.0 / `dynamol-transport` | 质心距离衰减漏检横向滑移节点相消且三维截断库仑违背电极等势边界 | 主动登记 | `crates/dynamol-transport/src/{fmo_coupling,electrostatics_2d}.rs` | `RESOLVED` |

---

## 失败记录详情

### `[FL-000]` 跨周期边界对力维里使用单原子坐标累加导致三斜盒压强偏差（基准示例条目）

* **发现日期**：2026-11-25
* **所属阶段与模块**：M0 / `crates/dynamol-cpu`
* **触发条件与复现现场**：256 粒子高倾斜度三斜盒（$b_x = 0.45 a_x$，含跨边界近邻对）下，用单原子绝对坐标计算全局维里会丢失周期镜像偏移 $\mathbf{H}\delta\mathbf{n}$，破坏平移不变性。
* **最终修复方案**：严格按 `PHYSICS_SPEC.md` 第 4.1 节，在逐对相互作用中直接使用最小镜像位移矢量 $\mathbf{r}_{ij}^{\text{MIC}}$ 累加对维里：$\Xi_{\alpha\beta} \mathrel{-}= \frac{1}{2} r_{ij,\alpha}^{\text{MIC}} F_{ij,\beta}$。
* **防复发回归测试**：`verification/tests/single_point.rs` 与 `verification/verify_l1.py`（正交盒、高倾斜三斜盒及跨边界二聚体仿射盒微扰有限差分）。
* **状态**：`RESOLVED`

---

### `[FL-002]` 固定步长中心差分在大体系 `f64` 总势能上的舍入与截断耦合

* **发现日期**：2026-11-25
* **所属阶段与模块**：M0-G1 / `verification/verify_l1.py`
* **根因诊断**：在 256 粒子高能三斜盒（`S2_TRICLINIC_256`）上，固定两点差分步长 $h = 10^{-6}\text{ nm}$ 同时受 `f64` 总势能求和舍入噪声与五阶导数截断余项限制；65 位与 85 位高精度独立外推复算证明 `dynamol-cpu` 解析力相对真值误差为 `6.39e-12`（远优于 `1e-8` 门禁）。
* **最终修复方案**：保留一次补偿求和与独立高精度解析参考复核脚本 `verification/prove_s2_stencil.py`，经独立交叉厂商物理审计闭环。
* **防复发回归测试**：`verification/prove_s2_stencil.py`、`verification/verify_l1.py`。
* **状态**：`RESOLVED`

---

### `[FL-003]` `S2_TRICLINIC_256` 强排斥粒子对的 `CPU` vs `Oracle` 尾数舍入差

* **发现日期**：2026-11-25
* **所属阶段与模块**：M0-G1 / `crates/dynamol-oracle/src/lib.rs`
* **根因诊断**：第 255–224 号强排斥近邻对（$r \approx 0.24498\text{ nm}$，$F_x \approx 8945.4\text{ kJ/(mol}\cdot\text{nm)}$）上，Oracle 使用 `sqrt(r2)` 后再求高次倒幂与 CPU 距离平方路径产生 `1.819e-12` 尾数差。
* **最终修复方案**：在保持 `dynamol-oracle` 独立全对 $O(N^2)$ 27 镜像搜索不变的前提下，将基础 LJ 力求值统一为无冗余开方的 $r^2$ 等价代数式，完整 `S2` 最大后端力差降至 `4.663e-15`（`< 1e-12` 门禁）。
* **防复发回归测试**：`verification/fixtures/repulsive_pair.lj`、`verification/tests/single_point.rs`、`verification/check_lj_reference.py`。
* **状态**：`RESOLVED`

---

### `[FL-004]` M3 Ewald 1-4 链拓扑缺少显式 `[ pairs ]` 块导致 GROMACS TPR `Coulomb-14` 为零

* **发现日期**：2026-12-03
* **所属阶段与模块**：M3 / `verification/fixtures/m3-ewald/chain-14/`
* **根因诊断**：GROMACS 中 `[ defaults ] gen-pairs = yes` 仅自动补全已列出的 `[ pairs ]` 条目参数，不会从键连接图自动生成 `[ pairs ]` 列表。
* **最终修复方案**：在 4 原子链参考拓扑中补齐显式 `[ pairs ] 1 4 1`，GROMACS 2026.3 双精度 TPR 输出 `Coulomb-14 = -14.781460360013 kJ/mol`，与独立直接 Ewald 参考总势能差降至 `5.16e-10 kJ/mol`。
* **防复发回归测试**：`verification/fixtures/m3-ewald/chain-14/`。
* **状态**：`RESOLVED`

---

### `[FL-005]` v1.13.0 `--polarizable` 亚分子极化分段与局域介电屏蔽修正

* **发现日期**：2026-12-15
* **所属阶段与模块**：v1.13.0 / `crates/dynamol-cli/src/morphology.rs`
* **根因诊断**：初版将共轭聚合物折叠为单质心并截断重原子数上限，丢失约 85% 极化体积，且在 Clausius–Mossotti 局域介电估计中重复计入去极化因子。
* **最终修复方案**：重构为亚分子极化分段（~15 重原子/段，100% 极化率守恒）+ 分布式过剩电荷场 Thole 阻尼自洽诱导（$\lambda_3, \lambda_5$）+ 裸极化率 Clausius–Mossotti $\varepsilon_{\text{loc}}$ + 外球 Born 连续介质项；在 `Binary` + `BT1..BT4` 五套 OPV 体系上 $\sigma_E$ 合理下降 34%–43%。
* **防复发回归测试**：`verification/verify_v1_13_0_features.py`。
* **状态**：`RESOLVED`

---

### `[FL-006]` `rayon` 多核非键对力归约顺序改变引发强排斥构型 1-ULP 结合律漂移

* **发现日期**：2026-12-27
* **所属阶段与模块**：v1.18.0 / `crates/dynamol-cpu/src/simd_lj.rs`
* **根因诊断**：并行计算每行粒子 `i` 的近邻对列表 `(j, f_ij)` 后，若在串行归约阶段先一次性执行 `forces[i] += row_sum_i`、再逐项执行 `forces[j] -= f_ij`，会使粒子累加顺序从串行参考的 `(-A + B)` 变为 `(B - A)`；在 `S2_perturbed_731_switch`（近邻强排斥力 `~1800 kJ/(mol·nm)`）中产生 `1.819e-12` 的 1-ULP 尾数差，触碰 `1.0e-12` 严苛门禁。
* **最终修复方案**：保持近邻搜索与 AVX-512F/AVX2 无融合 SIMD 对力求值 100% `rayon` 并行，在最终线性归约循环中按原始 `(i, j)` 对序同步执行 `forces[i] += fj; forces[j] -= fj;`，最大后端绝对偏差立即回落至 `4.441e-15 kJ/(mol·nm)`。
* **防复发回归测试**：`crates/dynamol-cpu/src/simd_lj.rs`（`parallel_and_avx2_c6c12_match_scalar_to_machine_precision`）、`verification/check_lj_reference.py`（27 组全通过）。
* **状态**：`RESOLVED`

---

### `[FL-007]` 共轭分子横向滑移前线轨道节点相消与平行板电极二维周期镜像静电闭环

* **发现日期**：2026-12-27
* **所属阶段与模块**：v1.18.0 / `crates/dynamol-transport/src/{fmo_coupling,electrostatics_2d,kpm_tlt}.rs`
* **根因诊断**：纯质心或最短接触指数衰减无法反映 HOMO/LUMO 反键节点在横向 $\pi$-滑移（`0.07–0.14 nm`）下的相位抵消与符号反转；双极性器件 kMC 采用三维截断库仑与固定小上限会低估二维薄膜长程屏蔽并违背 $z=0, L_z$ 导体电极等势边界条件。
* **最终修复方案**：默认启用单体正叠归一化的 `FmoSlaterKoster` $2p_\pi / 2p_\sigma$ 有符号轨道重叠模型；实现二维周期 Parry/Ewald（实空间 + 倒易 Fourier 平板项 + $k_\parallel=0$ 平面项）叠加交替电极镜像电荷级数与自镜像势垒降低，并在 `KPM-TLT` 中按 $\hbar\omega > 2 k_B T$ 分离高频量子分子内振动 Holstein–Peierls 极化子窄带重整化。
* **防复发回归测试**：`crates/dynamol-transport` 7 项物理不变量单元测试（横向滑移节点过零反转、Ewald $\alpha$ 拆分不变量 `< 2e-4 eV` 与电极边界电势趋零、极化子窄带单调性）。
* **状态**：`RESOLVED`

---

### `[FL-008]` ORCA 6.1.1 B3LYP/def2-SVP 实算揭露噻吩 Hückel $h_S$ 轨道反序与显式烷基侧链误纳入

* **发现日期**：2026-12-28
* **所属阶段与模块**：v1.19.0 / `crates/dynamol-transport/src/fmo_coupling.rs`
* **根因诊断**：在将 `FmoSlaterKoster` 电子耦合与本机 ORCA 6.1.1（B3LYP/def2-SVP ESD）乙烯及噻吩二聚体侧向滑移基准曲线逐点比对时，发现两处真实物理缺陷：(1) `huckel_atom_params` 对噻吩硫原子取值 `h_S = 0.45` 过低，导致无纵向节面的对称 $b_1$ 轨道能量反转至真实反对称 $a_2$ HOMO 之上，使噻吩空穴耦合在 `dx = 1.60 Å` 处缺失 DFT 节面零点（Pearson $R = -0.045$）；(2) 全原子含氢分子中，仅按重原子度 `<= 3` 过滤会将脂肪族 `sp3` 侧链（`-CH2-`、`-CH3`）误纳入 $\pi$-共轭骨架。
* **最终修复方案**：(1) 将 2-$\pi$-电子给体杂原子参数修正为标准 Streitwieser 值（噻吩 `h_S = 1.15`、硒吩 `h_Se = 1.05`），立即恢复噻吩真实 $a_2$ HOMO 排序，节面零点精确对齐 ORCA B3LYP/def2-SVP（`dx = 1.60 Å`，偏差 `0.00 Å`），乙烯 HOMO/LUMO 与噻吩 LUMO 分别达到 $R = 0.9999 / 0.9420 / 0.9977$；(2) 增加显式氢键合计数，按总配位数 `tot_deg >= 4` 严格剔除饱和 `sp3` 烷基侧链碳（保留端基 `=CH2` `sp2` 碳）。
* **防复发回归测试**：`crates/dynamol-transport/src/fmo_coupling.rs`（`fmo_excludes_explicit_aliphatic_alkyl_side_chains_from_pi_backbone`）、`verification/verify_fmo_vs_dft.py`（已接入 GitHub Actions CI 永久门禁）。
* **状态**：`RESOLVED`
