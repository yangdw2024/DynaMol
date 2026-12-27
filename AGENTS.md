# DynaMol 工程与科学计算行为宪章（AGENTS.md）

本文件是所有接入 DynaMol 仓库的 AI 编程 Agent（Codex、Claude Code、Antigravity 等）的**最高执行约束**。任何代码生成、重构、测试与优化操作，必须无条件服从以下五条铁律。

---

## 第一条：极简三角色协作与权限隔离纪律

DynaMol 按大型科学计算基础设施开发，严格执行**“开发、审计、裁决”三权分立**。写代码的 Agent 绝不拥有自我验收权：

| 角色定位 | 职责范围 | 严格权限边界（禁止越权） |
| :--- | :--- | :--- |
| **1. 主研编码手**<br>*(Implementer)* | 依据 `PHYSICS_SPEC.md` 编写与维护 `crates/` 下的 Rust/CUDA 代码与单元测试 | **严禁**修改 `PHYSICS_SPEC.md` 与 `ACCEPTANCE_CRITERIA.md`；**严禁**跳过双层对照直接宣布里程碑完成 |
| **2. 独立物理审计官**<br>*(Auditor)* | 使用与主研不同厂商的推理模型，审查公式推导、边界条件、维里/静电实现与潜在系综假象 | 不直接向主分支提交大规模业务代码；拥有对物理实现漏洞的**一票否决权** |
| **3. 自动化科学裁决器**<br>*(Adjudicator)* | `verification/` 下的确定性数值验证流水线（L1 微积分 + L2 GROMACS 2026 基准 + L3 系综统计） | 唯一最终验收标准；任何模型主观陈述“逻辑正确”均视为无效 |

### 代码洁净室（Clean-Room）与架构边界
* **协议合规**：GROMACS 为 LGPL-2.1，LAMMPS 为 GPL-2.0。学习其论文与公开文档中的算法原理后，**必须独立用 Rust/CUDA 重新推导编写，严禁直接复制或逐行翻译其 C/C++ 源码**。
* **规范驱动**：所有单位（`nm`、`ps`、`kJ/mol`、`amu`、`e`）、常数、截断公式与维里符号必须逐字对齐 `PHYSICS_SPEC.md`。未写入规范的物理近似禁止擅自引入。
* **前后端解耦**：`dynamol-core` 与 `dynamol-cpu` 保持纯 `f64` 物理清晰布局；`float4` 打包、空间排序与分簇结构隔离在 `dynamol-cuda` 内部。

---

## 第二条：D/E 盘缓存强制隔离与原始数据保护铁律

本机系统盘（`C:\`）空间严格受限，且仓库外存有不可替代的既有科研数据。Agent 在执行任何构建、测试或脚本前必须遵守以下磁盘铁律：

1. **禁止污染 `C:\` 盘**：
   * 严禁将 `target/`、临时轨迹、测试缓存或 NVIDIA 编译缓存写入 `C:\`。
   * 运行 `cargo`、`nvcc`、`pytest` 或基准脚本前，**必须确认以下环境变量已显式指向 D 盘或 E 盘**（并在 `.cargo/config.toml` 中固化）：
     ```powershell
     $env:CARGO_TARGET_DIR = "<WORKSPACE_ON_D_OR_E>\.cache\cargo_target"
     $env:TEMP             = "<WORKSPACE_ON_D_OR_E>\.cache\tmp"
     $env:TMP              = "<WORKSPACE_ON_D_OR_E>\.cache\tmp"
     $env:CUDA_CACHE_PATH  = "<WORKSPACE_ON_D_OR_E>\.cache\nv_compute"
     ```
   * 每次执行完大型测试或基准后，及时清理 `.cache\tmp` 中的临时大体积轨迹文件。
2. **既有科研目录只读红线**：
   * 仓库外的本地既有科研数据目录**一律视为只读数据源**。
   * 严禁在原目录内写入测试产物、修改历史日志或覆盖任何 `.gro` / `.top` / `.itp` / `.tpr` / `.xtc` 文件；所有基准测试必须将输入拷贝至工作区 `.cache/runs/` 隔离执行。

---

## 第三条：两次物理报错强制熔断规则（Stop-the-Line）

AI 在编写分子动力学与 CUDA 核函数时，极易陷入“打补丁掩盖物理错误”的死循环。一旦触发以下任一情况，**立即执行熔断**：

* **熔断触发条件**：
  1. 同一项物理/数值验证测试（如力有限差分、盒微扰维里校验、NVE 能量收敛阶、GPU vs CPU 误差、GROMACS 单点比对）**连续修复 2 次仍未通过**；
  2. 出现静默 `NaN` / `Inf`、定点累加溢出（`ERR_FORCE_OVERFLOW`）或粒子穿透边界，且首轮修复后复现。
* **熔断执行动作（4 步强制流程）**：
  1. **立即停手**：禁止发起第 3 次盲目改代码尝试；保留当前失败的输入构型、随机种子、编译参数与完整误差日志。
  2. **登记失败账本**：在 `docs/FAILURE_LEDGER.md` 中新增一条状态为 `OPEN` 的失败记录，写明失败现象与已被证伪的错误假设。
  3. **召唤独立审计官**：将相关代码片段、`PHYSICS_SPEC.md` 对应章节与失败现场打包，移交**独立物理审计模型**（非当前编码模型）从第一性原理做根因诊断。
  4. **回归固化闭环**：只有审计官给出明确数学/代码根因并修复通过后，才能将账本状态改为 `RESOLVED`，且**必须将触发本次失败的最小用例固化为 `verification/` 下的永久回归测试**。

---

## 第四条：绝对禁止篡改 `ACCEPTANCE_CRITERIA.md` 阈值红线

科学可信度具有一票否决权。以下行为被列为**一级违规红线**，触发即判定任务失败：

* **严禁放宽容差阈值**：禁止为了“让 CI 变绿”而私自修改 `ACCEPTANCE_CRITERIA.md` 或测试代码中的误差上限（例如将力有限差分容差从 `1e-8` 改为 `1e-4`，或放宽 GROMACS 单点比对阈值）。
* **严禁削弱参考基准**：禁止让 `dynamol-cpu` 与 `dynamol-oracle` 共享同一套邻居表/截断查找代码（两者算法实现必须保持物理独立）；禁止用 mock 数据替代真实的 `GROMACS 2026` 基准输出。
* **严禁隐藏溢出与异常**：GPU 核函数检测到力溢出或异常坐标时必须主动置位错误标志并中止，严禁通过截断最大值（Clamp）静默掩盖物理爆炸。
* **变更审批要求**：若确因硬件浮点极限需调整某项容差，必须由人类项目负责人与独立物理审计官共同签批，并在变更记录中给出严格误差传播证明。

---

## 第五条：每次提交前的强制自检清单

在向用户汇报“某项功能已完成”之前，Agent 必须在终端实际运行并核对以下 5 项，缺一不可：

1. **构建隔离检查**：确认系统盘未新增目标文件，所有产物均在工作区 `.cache/` 下。
2. **双层参考对齐**：`dynamol-cpu`（邻居表）与 `dynamol-oracle`（纯 $O(N^2)$ 暴力核）在正交盒与高倾斜三斜盒上的能量/力差异满足 M0-G1 标准。
3. **微分自洽校验**：解析力与中心有限差分、解析维里与仿射盒微扰有限差分全部通过。
4. **跨引擎基准校验**：涉及已覆盖物理项时，与独立 `GROMACS 2026` 单点能量、逐原子力、维里张量对齐。
5. **账本状态清零**：`docs/FAILURE_LEDGER.md` 中不存在与当前模块相关的未关闭（`OPEN`）阻塞条目。

---

---

## 第六条：模块化体积上限、位级守恒 SIMD、双层 GPU CI 与顶刊物理审稿红线（v1.18+ 永久生效）

为彻底杜绝“巨型单文件膨胀、核心算法锁死 CLI、CUDA 编译盲区、并行浮点结合律漂移及物理经验近似被顶刊审稿人一票否决”五类系统性隐患，自 `v1.18.0` 起所有迭代强制执行以下六项工程与物理门禁：

1. **单文件体积硬上限与 Library-First 求解器解耦**：
   * `crates/` 下任意单一生产源文件（`.rs`、`.cu`、`.cuh`）**严禁超过 `3,500` 行**（CI 卫生门禁自动阻断）。新增 CUDA 核函数必须按物理域拆分至独立 `.cuh`/`.cu` 头模块，新增 Rust 模块必须按职责拆分子模块。
   * 所有可复用的统计力学、自由能与电荷输运求解器（如 `REMD`、`WHAM`、`MBAR`、`Thole`、`KPM-TLT`、`FMO`、二维周期静电等）**必须沉淀在独立公共库 crate**（`dynamol-sampling`、`dynamol-transport`、`dynamol-core`、`dynamol-cpu`）并导出清晰 Rust API，**严禁**写回 `dynamol-cli/src/` 命令胶水层。
2. **多核并行 + 无融合 IEEE-754 SIMD 与确定性对序归约**：
   * CPU 热点算子必须同时具备 `rayon` 多核并行与显式无融合 IEEE-754 矢量化（`AVX-512F` `f64x8` / `AVX2` `f64x4` + 标量回退），**严禁**在受 `ACCEPTANCE_CRITERIA.md` `< 1e-12` 门禁约束的基础非键核中使用改变舍入路径的 FMA 指令。
   * 多线程对力归约必须按确定性 `(i, j)` 粒子对顺序同步累加 `f[i] += fj; f[j] -= fj`（参考 `FAILURE_LEDGER.md` `[FL-006]`），严禁先归约行和再写回对易项导致强排斥微扰下出现 1-ULP 结合律漂移。
3. **顶刊物理审稿红线（拒绝无声明经验退化与硬编码魔数上限）**：
   * 共轭有机分子电荷转移耦合默认采用含轨道节点相位的 `FmoSlaterKoster`（捕捉横向 $\pi$ 滑移节点相消与符号反转），经验指数衰减仅允许作为显式 `--coupling-model distance-decay` 对照基准。
   * 双极性器件 kMC 严禁引入未开放的小整数载流子对硬编码截断（如 `.clamp(8, 32)`），薄膜器件静电必须采用二维周期 Parry/Ewald 求和叠加平行板导体电极镜像电荷级数与自镜像势垒降低，高频量子分子内振动（$\hbar\omega > 2 k_B T$）必须与低频经典分子间热无序显式分离。
   * 薄膜周期平板（`--3dc` / `--z-walls`）晶格弛豫应使用锁定正交 $Z$ 轴的二维面内剪切控压 `BarostatMode::AnisotropicXy`（`pcoupltype = anisotropic-xy`）。
4. **GROMACS 上游生态预处理器与力场库全兼容**：
   * `dynamol-io` 对 `.top` / `.itp` / `.mdp` 的任何修改必须保持完整 C 预处理器语义（`#define`、`#undef`、`#ifdef`、`#ifndef`、`#else`、`#endif` 嵌套条件编译、正文标识符宏展开、`.mdp` `define = -D...` 注入）以及 `$GMXLIB` / `$DYNAMOL_INCLUDE_PATH` / `-I` 外部力场目录检索与 `..` 路径穿越拦截。
5. **双层 CUDA CI 门禁与预编译 `-cuda` / `-cpu` 双通道自动回退分发**：
   * `.github/workflows/ci.yml` 必须常态化运行云端 `cuda-compile-gate`（`nvcc` + `cargo clippy --workspace --all-features --all-targets --locked -- -D warnings`），确保 `--features cuda` 永不落入 CI 盲区。
   * `.github/workflows/release.yml` 必须同步产出 `-cuda` 与 `-cpu` 预编译资产并包含幂等 `publish-npm` / `publish-pypi` 作业；`npm` 与 `PyPI` 薄启动器必须自动探测本机 NVIDIA 显卡驱动并在无驱动环境平滑回退至 `-cpu`。
6. **生产零 `.unwrap()`、零字面量盘符与全子清单版本单一事实源**：
   * `crates/*/src/**/*.rs` 生产代码段（`#[cfg(test)]` 之前）严格保持 **0 处 `.unwrap()`**；所有被追踪文件（含单测源码与文档）严禁出现硬编码本机盘符字面量（单测路径拒绝用例须使用 `format!` 动态拼接）。
   * 发版前确认根 `Cargo.toml`、全部子 crate 依赖版本、`npm/package.json`、`npm/index.js`、`packaging/pypi/pyproject.toml`、`__init__.py`、`CITATION.cff`、`docs/index.html` 与 `dynamol --version` 100% 一致，并随大版本同步维护 `paper/paper.md` 方法学手稿。

---

<!-- OPV-ECOSYSTEM-GOVERNANCE-V1 -->
## OPV 全链路生态协同与顶刊出图执行规范

> 本仓库属于 **yangdw2024 有机光电（OPV/OSC）8 仓库一体化计算生态**（`osc-papers-daily` → `MolForge` → `CalChem`/外部量化 → `WaveCraft` → `DynaMol`/`GROMACS-GUI`/`GROMACS-Studio`/`LAMMPS` → `MolNova`）。完整架构图、3 份跨仓库 JSON 契约与跨仓执行提示词请务必先阅读 **[`docs/OPV_ECOSYSTEM_BLUEPRINT.md`](docs/OPV_ECOSYSTEM_BLUEPRINT.md)**。

- **本仓库唯一核心定位（`DynaMol`）**：无头 Rust + CUDA 经典分子动力学核心引擎（对标 GROMACS `gmx` 全功能 + 有机光电薄膜原位蒸发、增强采样、混合 ML/MM 与 KPM-TLT/ToF 输运垂类优化）
- **本仓库必须承担的职责**：
  - 通用 GROMACS 兼容力场与高性能 CPU (`f64` 双核) / CUDA Graph 驻留积分核
  - OPV 垂类专精：事务级动态溶剂蒸发、Yeh–Berkowitz `3dc`、9-3 Z-墙、Thole 极化、KPM-TLT、3D 双极性 ToF kMC 与 Onsager–Braun 器件效率闭环
  - 无头生态标准输出：`--telemetry-jsonl`、`--xvg-out`、`--molnova-scene`（`molnova.scene.v1`）与 `verification/pub_plot_style.py`（`ecofig.style.v1`）
- **本仓库严禁越界的红线**：
  - 严禁为 DynaMol 单独新建独立 GUI 仓库（桌面控制台复用 `GROMACS-GUI`、`GROMACS-Studio` 与 `MolForge`）
  - 严禁在 DynaMol 内重写 3D 交互渲染器（大体系 3D 渲染与 VMD 级出版出图移交 `MolNova`）
- **跨仓库数据与出图契约**：消费 `dynamol.run_bundle.v1`、`opv.qc_couplings.v1`；产出 `telemetry.jsonl`、`.xtc`/`.dmtj`、`.xvg`/CSV、`molnova.scene.v1`；2D 图表严格遵循 `ecofig.style.v1`。
- **顶刊出版级出图强制标准（对齐 WaveCraft `ecofig.style.v1` & MolNova `molnova.scene.v1`）**：
  - 2D 图表一律与深色 UI 壳层解耦，默认纯白底 `#FFFFFF`（或 Alpha 透明底 `transparent-pub`），采用 Bold Arial/Helvetica（中文配宋体/微软雅黑）+ 真数学/LaTeX 符号排版（禁代码下划线与 `uppercase` 破坏符号），默认采用 `okabe-ito` / `classic-br` 顶刊色盲友好调色板（禁用 Matplotlib 默认 `tab10`），同步支持 600 DPI PNG/TIFF + 真矢量 SVG + Origin CSV / 三线表导出；
  - 3D 顶刊渲染统一遵循线性色彩空间与 `molnova.scene.v1` 场景移交契约，交由 `MolNova` 输出超越 VMD + Tachyon 质感的 600 DPI 透明/白底高光 AO 大图。
