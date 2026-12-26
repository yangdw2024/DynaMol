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
