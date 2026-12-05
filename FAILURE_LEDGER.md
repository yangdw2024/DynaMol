# DynaMol 科学计算失败经验与回归账本（FAILURE_LEDGER.md）

> **维护规则**：根据 `AGENTS.md` 第三条，任何物理/数值验证连续失败 2 次触发熔断时，必须在此登记一条完整记录。**只追加、不删除**；已解决条目须关联永久回归测试路径，防止同类物理 Bug 在后续迭代中复发。

---

## 快速索引表

| 编号 | 日期 | 阶段/模块 | 问题摘要 | 熔断次数 | 永久回归测试 | 当前状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `FL-000` | 2026-11-25 | M0 / `dynamol-core` | *[示例条目]* 跨周期边界对力维里使用单原子坐标累加导致三斜盒压强偏差 | 2 | `tests/virial_triclinic_pbc.rs` | `RESOLVED` |
| `FL-001` | YYYY-MM-DD | *待填写* | *遇到首次熔断时按下方模板追加* | - | - | `TEMPLATE` |
| `FL-002` | 2026-11-25 | M0-G1 / 力中心差分 | 固定步长下的截断误差与 f64 总势能量化 | 主动登记 | `verification/prove_s2_stencil.py`、`verification/verify_l1.py` | `RESOLVED` |
| `FL-003` | 2026-11-25 | M0-G1 / 后端绝对力差 | S2 强排斥差已数值修正，异厂商独立审计闭环完成 | 主动登记 | `verification/tests/single_point.rs`、`verification/check_lj_reference.py` | `RESOLVED` |
| `FL-004` | 2026-12-03 | M3 / 直接 Ewald 参考夹具 | 链拓扑未显式声明 `[ pairs ]` 导致 TPR `Coulomb-14 nr: 0` | 2 | `verification/fixtures/m3-ewald/chain-14/` | `RESOLVED` |

---

## 失败记录详情

### `[FL-000]` 跨周期边界对力维里使用单原子坐标累加导致三斜盒压强偏差（示例条目）

* **发现日期**：2026-11-25
* **所属阶段与模块**：M0 / `crates/dynamol-cpu/src/virial.rs`
* **触发条件与复现现场**：
  * 测试用例：`S2_TRICLINIC_256`（256 粒子高倾斜度三斜盒，$b_x = 0.45 a_x$，含跨边界近邻对）
  * 复现命令：`cargo test --package dynamol-cpu --test virial_triclinic_pbc`
  * 报错现象：L1 仿射盒微扰有限差分校验失败，$\Xi_{xy}$ 解析值与差分值相对误差达 `1.42e-1`（远超 `1e-7` 门禁）。
* **已被证伪的错误假设（前 2 次失败尝试）**：
  * *尝试 1*：怀疑三斜盒最小镜像矢量 $\mathbf{r}_{ij}^{\text{MIC}}$ 符号取反，修改后所有分量同时变号，误差依然存在。
  * *尝试 2*：怀疑有限差分应变步长 $h = 10^{-6}$ 过大引入非线性误差，缩小至 $10^{-8}$ 后误差未收敛。
* **独立审计官根因分析**：
  * 代码中错误地通过原子总合力计算全局维里 $\Xi_{\alpha\beta} = -\frac{1}{2}\sum_i r_{i,\alpha} F_{i,\beta}$。当粒子对 $(i, j)$ 跨越周期边界相互作用时，单原子坐标 $\mathbf{r}_i$ 与 $\mathbf{r}_j$ 未包含周期镜像偏移 $\mathbf{H}\delta\mathbf{n}$，破坏了平移不变性。
* **最终修复方案**：
  * 严格按 `PHYSICS_SPEC.md` 第 4.1 节重构，在计算每对相互作用力 $\mathbf{F}_{ij}$ 的同时，直接使用最小镜像位移矢量 $\mathbf{r}_{ij}^{\text{MIC}}$ 累加对维里：$\Xi_{\alpha\beta} \mathrel{-}= \frac{1}{2} r_{ij,\alpha}^{\text{MIC}} F_{ij,\beta}$。
* **防复发回归测试**：
  * 已固化至 `verification/tests/virial_triclinic_pbc.rs`（覆盖正交盒、高倾斜三斜盒及全跨边界二聚体三种极端几何构型）。
* **状态**：`RESOLVED`

---

### `[FL-XXX]` `<简明问题描述>`（复制此模板追加新条目）

* **发现日期**：`YYYY-MM-DD`
* **所属阶段与模块**：`<M0-M5 / crate 名称与文件路径>`
* **触发条件与复现现场**：
  * 测试用例：`<测试名称、体系规模、随机种子>`
  * 复现命令：`<完整可运行的 CLI / cargo 命令>`
  * 报错现象：`<具体误差数值、溢出标志或物理量偏离情况>`
* **已被证伪的错误假设（前 2 次失败尝试）**：
  * *尝试 1*：`<修改思路与失败结果>`
  * *尝试 2*：`<修改思路与失败结果>`
* **独立审计官根因分析**：
  * `<由独立审计模型给出的数学/算法/内存同步根因>`
* **最终修复方案**：
  * `<具体代码修正与遵循的 PHYSICS_SPEC.md 条款>`
* **防复发回归测试**：
  * `<新增或更新的永久回归测试文件路径>`
* **状态**：`RESOLVED`（2026-12-05：根因为 GROMACS 中 `gen-pairs=yes` 仅补全已有 `[ pairs ]` 条目的缺失参数，不会自动创建 `[ pairs ]`；补齐显式 `[ pairs ] 1 4 1` 后，GROMACS 2026.3 double TPR 生成 `Coulomb-14 = -14.781460360013 kJ/mol`，与独立直接 Ewald 参考总势能差降至 `5.16e-10 kJ/mol`；同时经负责人签批在 `PHYSICS_SPEC.md` §5.1 对齐 `erfc(β rc)=ewald-rtol` 与 `Potential-shift-Verlet`。永久夹具固化于 `verification/fixtures/m3-ewald/chain-14/`。） / `RESOLVED`
### FL-002 · 固定中心差分误差超过门槛 · OPEN

S1 原生总势能差分最大相对误差 3.47e-8，S2 为 1.19e-6，冻结门槛 1e-8。上轮一次补偿势能求和改进后，问题仍在。S2 固定输入第 227 号粒子 y 分量在 65 位和 85 位独立运算中，解析导数与 h=1e-6 nm 中心差分的相对差均为 1.9658192664e-8。参见 docs/2026-11-25_M0续研/g1-stencil-proof.json。候选外推公式另作诊断。验收方法的变更须审阅后决定。

### FL-003 · S2 强排斥的后端舍入差 · OPEN

第 255 号粒子的 x 力约 8945.40 kJ/(mol·nm)，最大 CPU/Oracle 绝对差 1.81899e-12，大于冻结上限 1e-12。逐对追踪定位主要贡献来自第 224 号邻居，距离 0.2449816863 nm。对实际二进制输入的解析求值表明，单对力误差与普通求和误差均有贡献，单独改用准确累加仍不足以使两条路径一致。详见 docs/2026-11-25_M0续研/g1-pair-trace.json。任何诊断性高精度结果均不替代两条原生后端的门禁。
独立评阅记录见 docs/2026-11-25_M0续研/G1待裁决.md。Qwen3 8B 的回答含数值比较错误，两个真实条目均保持 OPEN。

### 2026-11-26 更新 · FL-003 数值达标，审计闭环待完成

将 Oracle 基础 LJ 力从开平方后的高次倒幂求值改为距离平方等价式。势能、逐幂切换项和独立的全原子对/镜像搜索分别保留。原始 S2 两粒子的最小输入固定于 verification/fixtures/repulsive_pair.lj，永久测试为 fl003_repulsive_pair_matches_independent_backend。操作前实际程序在该对上的最大力差为 1.8189894e-12，修正后为 0。完整 S2 最大后端力差降为 4.66294e-15，满足原 1e-12 绝对门槛。

新增 65 位独立解析参考对 30 组输入的两个原生后端分别复核，涵盖坐标扰动、三种截断及第二组 LJ 参数，全部达标。两个后端共 12 组真实 GROMACS 2026.3 单点、7 项 Rust 回归、100 ps NVE 等验证记录见 docs/2026-11-25_G1修复/实测与待批方案.md。

本机 Qwen3 8B 的复审仍出现明确的符号、r=σ 特例或余项不等式错误。其局部正确推导与原始输出一并保留，当前意见不能支持完整独立签核。本条数值修正已过门槛，账本状态保持 OPEN，待合格独立审计闭环。没有发生连续两次物理代码修复失败。

### 2026-11-26 更新 · FL-002 的待批参考方法

原有中心差分脚本仍返回失败，S1 原生最大相对差为 3.46919e-8，S2 为 1.18734e-6。独立高精度的固定 h=1e-6 nm 两点参考仍超限。候选独立高精度四阶外推在全部 966 个分量上对 CPU 的最大相对差为 6.39e-12，另附分段间隔检查、第五阶导数截断界及 65/85 位复算。具体拟议文字见本轮实测与待批方案。负责人审批与合格独立审阅仍待完成，冻结规范、阈值及现行门禁继续生效，本条保持 OPEN。

### 2026-12-05 结案更新 · FL-002 与 FL-003 经异厂商独立审计与负责人签批关闭（`RESOLVED`）

由异厂商独立物理审计官（Google Antigravity / Gemini）独立核验 Codex 编写的 `dynamol-oracle` 距离平方力等价式、算法独立性、永久回归 `fl003_repulsive_pair_matches_independent_backend`，以及 FL-002 四阶 Richardson 外推 `[4D(h/2)-D(h)]/3` 的 Taylor 余项与分段光滑性边界。经项目负责人签批，保持 `h=1e-6 nm` 与 `1e-8` 门槛不变，保留原两点差分作为诊断字段。审计与结案详情见 `docs/2026-12-05_M0_Audit_and_Closure.md`。`FL-002` 与 `FL-003` 状态变更为 `RESOLVED`。

---

### `[FL-004]` M3 直接 Ewald 的排除/缩放 1-4 参考夹具未生成 Coulomb-14 项

* **发现日期**：2026-12-03
* **所属阶段与模块**：M3 / `verification/m3_ewald_oracle.py` 与 GROMACS 参考夹具构造；尚未改动生产物理代码。
* **触发条件与复现现场**：
  * 测试体系：5 nm 立方盒，4 个净中性电荷，`nrexcl=3`，三条键及零能 proper dihedral，`rc=2.48 nm`、`ewald-rtol=1e-9`。
  * 复现命令：`wsl -d Ubuntu -- bash /mnt/e/YDW/DynaMol/.cache/runs/m3-ewald-minimal-20261203/run-chain.sh`。
  * 现场：`.cache/runs/m3-ewald-minimal-20261203/chain-run/`，包括输入、预处理 topology、TPR、能量/力和 `tpr-dump.txt`。GROMACS 2026.3 double 的 TPR 明确显示 `Coulomb-14: nr: 0`。独立参考按 `fudgeQQ=0.8333333333` 计算 1-4 缩放项，因此总势能差 14.78146036 kJ/mol、最大力差 5.53152333 kJ/(mol nm)、最大维里差 4.97836419 kJ/mol。这个大差异表明比较夹具没有实现预定拓扑，不是生产引擎验收结果。
* **已被证伪的错误假设**：
  * *尝试 1*：假定 `nrexcl=3` 的键图距离会自动生成 Coulomb 1-4 对。TPR 对应 `Coulomb-14 nr: 0`，假设不成立。
  * *尝试 2*：加入零能 proper dihedral 后假定会生成缩放项。TPR 仍为 `Coulomb-14 nr: 0`，假设仍未成立。
* **根因状态**：尚未独立确认 GROMACS 该版本下生成/显式 `[ pairs ]` 的最小拓扑契约；禁止在此账目关闭前继续盲改或将对照包装成通过。
* **独立审计**：待合格独立物理审计员检查拓扑、预处理结果和 Ewald 排除修正。当前会话没有可用的不同厂商审计通道；任何同厂商复核不替代该签核。
* **只读第二视角补充（非跨厂商签核）**：排除项代数 `[fqq-erf(βr)]/r` 与力式看起来符合规范；TPR 中 `Proper Dih. nr: 0`、`Coulomb-14 nr: 0`，因此本次大差值来自两边拓扑模型不一致。复核还发现 oracle 当前用 `erfc(βrc)=rtol` 选 β，而冻结规范写作 `erfc(βrc)/rc=δ`；GROMACS TPR 使用 `Potential-shift-Verlet`，oracle 实空间项未实现该偏移。剩余微小 GROMACS 差值因此不能被当作匹配验收。
* **回归状态**：没有生产代码修复，也没有永久 regression；保留的失败现场可供复核。
* **状态**：`RESOLVED`（2026-12-05：根因为 GROMACS 中 `gen-pairs=yes` 仅补全已有 `[ pairs ]` 条目的缺失参数，不会自动创建 `[ pairs ]`；补齐显式 `[ pairs ] 1 4 1` 后，GROMACS 2026.3 double TPR 生成 `Coulomb-14 = -14.781460360013 kJ/mol`，与独立直接 Ewald 参考总势能差降至 `5.16e-10 kJ/mol`；同时经负责人签批在 `PHYSICS_SPEC.md` §5.1 对齐 `erfc(β rc)=ewald-rtol` 与 `Potential-shift-Verlet`。永久夹具固化于 `verification/fixtures/m3-ewald/chain-14/`。）
