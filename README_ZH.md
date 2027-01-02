<div align="center">

<img src="./docs/assets/icon.svg" width="82" height="82" alt="DynaMol 矢量图标" />

# DynaMol

**`1.79 MB` 洁净室 Rust + CUDA 经典分子动力学引擎 —— 原生兼容 GROMACS、自包含 GPU 便携包，30 秒跑通 OPV 薄膜挥发与量子输运。**

[![CI](https://github.com/yangdw2024/DynaMol/actions/workflows/ci.yml/badge.svg)](https://github.com/yangdw2024/DynaMol/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/yangdw2024/DynaMol?color=0ea5e9&label=Release)](https://github.com/yangdw2024/DynaMol/releases)
[![PyPI](https://img.shields.io/pypi/v/dynamol?color=2563eb&label=PyPI)](https://pypi.org/project/dynamol/)
[![npm](https://img.shields.io/npm/v/@yangdw2024/dynamol?color=dc2626&label=npm)](https://www.npmjs.com/package/@yangdw2024/dynamol)
[![Crates.io](https://img.shields.io/crates/v/dynamol-cli?color=d97706&label=crates.io)](https://crates.io/crates/dynamol-cli)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yangdw2024/DynaMol/blob/main/notebooks/DynaMol_OPV_Quickstart_Colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](./LICENSE)

<p>
  <a href="https://yangdw2024.github.io/DynaMol/">官方网站</a> ·
  <a href="https://yangdw2024.github.io/DynaMol/demo.html">在线 OPV 交互沙盒</a> ·
  <a href="https://yangdw2024.github.io/DynaMol/manual.html">中文详细说明书</a> ·
  <a href="./docs/TUTORIAL.md">零基础教程</a> ·
  <a href="./docs/VALIDATION.md">科学验证与基准</a> ·
  <a href="./paper/paper.md">JOSS 手稿</a>
</p>

<p><a href="./README.md">English</a> · <strong>简体中文</strong></p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./docs/assets/hero-light.svg" />
  <img src="./docs/assets/hero-light.svg" width="920" alt="DynaMol v2.0.2 洁净室架构图：原生 GROMACS 输入、双神谕 f64 与 CUDA Graph 核心、五大发布渠道与 OPV 生态协同" />
</picture>

</div>

> **科学诚实声明（`v2.0.2`）**：`dynamol-cuda` 当前聚焦于单卡全驻留极速积分（尚无跨节点 MPI 域分解；`dynamol-core::dd` 为单点 Z-slab 原型）。开启 `--3dc` 或 `--z-walls` 时要求 `cx = cy = 0`（支持 `--anisotropic-xy` 锁定 $L_z$）。短时加速蒸发基准（`1.0–1.5 ps`）用于验证引擎数值对齐与全流程闭环——定量器件迁移率预测需配合多纳秒退火与第一性原理 DFT 耦合（`opv.qc_couplings.v1`）。详见 [`docs/VALIDATION.md`](./docs/VALIDATION.md) 与 [`FAILURE_LEDGER.md`](./FAILURE_LEDGER.md)（`OPEN = 0`）。

---

## 开箱即用实拍演示（真实 `v2.0.2` 终端与界面）

无需 `.tpr` 预处理、无需安装 CUDA Toolkit、无需自备输入文件：Windows 双击解压包内的 `DynaMol_QuickStart.bat`，或在任意空文件夹执行 `dynamol doctor && dynamol demo` 即可跑通完整科学自检并导出 9 张 Origin 绘图 CSV。

<p align="center">
  <img src="./docs/media/demo.gif" width="900" alt="DynaMol v2.0.2 开箱即用实拍演示：空目录体检、demo 生成 9 张 CSV、交互挥发沙盒、离线中文手册与 600 DPI 图表" />
</p>

| 在线 2D OPV 挥发交互沙盒 | 12 章可检索中文说明书（随包离线附带） | 双主题中英双语官网门户 |
| :---: | :---: | :---: |
| [![在线 OPV 挥发交互沙盒](./docs/media/sandbox_demo.png)](https://yangdw2024.github.io/DynaMol/demo.html) | [![中文详细说明书](./docs/media/manual_preview.png)](https://yangdw2024.github.io/DynaMol/manual.html) | [![DynaMol 官网门户](./docs/media/portal_preview.png)](https://yangdw2024.github.io/DynaMol/) |
| [免安装打开沙盒 →](https://yangdw2024.github.io/DynaMol/demo.html) · 直观校验 `--evap-z` 与 `3dc` | [打开中文说明书 →](https://yangdw2024.github.io/DynaMol/manual.html) · 已内置于每个发行包 | [访问官网 →](https://yangdw2024.github.io/DynaMol/) · 交互安装器与 600 DPI 图库 |

---

## 30 秒极速安装

### Python (`pip`) · Node.js (`npx`) · Homebrew · 源码 (`cargo`)

```bash
# 推荐：自动探测本机 NVIDIA GPU 并下载 SHA-256 校验后的最优预编译二进制（无卡平滑回退 CPU）
pip install -U dynamol
# Ubuntu 24.04 / Debian 12 / Homebrew macOS 等 PEP 668 环境请用：pipx install dynamol

# Node.js 免安装直跑
npx @yangdw2024/dynamol doctor

# Homebrew（macOS / Linux）
brew install --formula https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol.rb

# 源码编译（添加 --features cuda 开启 NVIDIA GPU sm_80..sm_120）
cargo install dynamol-cli
```

> **直接让你的 AI Agent 帮你安装并自检**：
> ```text
> 请帮我安装 DynaMol（pip install -U dynamol），运行 `dynamol doctor` 检查 CPU 核心与 NVIDIA CUDA GPU 状态，然后在空目录跑一遍 `dynamol demo` 并汇报自检耗时与生成的 CSV 清单。
> ```

### GitHub Releases 绿色便携包（`v2.0.2`）

每个压缩包均内置 `SHA256SUMS.txt`、离线说明书（`docs/manual.html`、`docs/TUTORIAL.md`）、`examples/` 以及一键防闪退启动脚本（`DynaMol_QuickStart.bat` / `start_dynamol.sh`）。

| 系统平台 | 预编译包文件名 | 体积 | 架构与 GPU 说明 |
| :--- | :--- | ---: | :--- |
| **Windows x64（CPU 版）** | [`dynamol-windows-x86_64-cpu.zip`](https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol-windows-x86_64-cpu.zip) | **1.79 MB** | 纯 Rust 多核 `f64` AVX2/512 |
| **Windows x64（CUDA 12 版）** | [`dynamol-windows-x86_64-cuda.zip`](https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol-windows-x86_64-cuda.zip) | **192.47 MB** | 已内置 `cudart`/`cufft` DLL（免装 CUDA Toolkit） |
| **Linux x64（CPU 版）** | [`dynamol-linux-x86_64-cpu.tar.gz`](https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol-linux-x86_64-cpu.tar.gz) | **1.98 MB** | 纯 Rust 多核 `f64` |
| **Linux x64（CUDA 12 版）** | [`dynamol-linux-x86_64-cuda.tar.gz`](https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol-linux-x86_64-cuda.tar.gz) | **193.05 MB** | 自包含 `$ORIGIN/lib` CUDA 12 动态库 |
| **macOS Apple Silicon** | [`dynamol-macos-arm64-cpu.tar.gz`](https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol-macos-arm64-cpu.tar.gz) | **1.75 MB** | 原生 arm64 CPU |
| **macOS Intel** | [`dynamol-macos-x86_64-cpu.tar.gz`](https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol-macos-x86_64-cpu.tar.gz) | **1.93 MB** | 原生 x86_64 CPU |
| **校验清单与 Homebrew** | [`SHA256SUMS.txt`](https://github.com/yangdw2024/DynaMol/releases/latest/download/SHA256SUMS.txt) · [`dynamol.rb`](https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol.rb) | — | 哈希校验清单与 Homebrew 配方 |

> **启动器环境变量**：`pip` / `npx` 均支持 `DYNAMOL_VARIANT=auto|cuda|cpu`（别名 `DYNAMOL_ACCEL`）、`DYNAMOL_CACHE_DIR` 与 `DYNAMOL_BIN`。免安装可直连 [**在线 OPV 交互沙盒**](https://yangdw2024.github.io/DynaMol/demo.html) 或 [**Google Colab 免费 T4 GPU Notebook**](https://colab.research.google.com/github/yangdw2024/DynaMol/blob/main/notebooks/DynaMol_OPV_Quickstart_Colab.ipynb)。

### 空文件夹前三步（零前置文件即可跑通）

```bash
dynamol doctor         # 体检 CPU/CUDA 并完成 3 项内置 f64 科学自检（<150 ms）
dynamol demo           # 免文件一键跑通 MD + 导出 9 张 Origin 绘图 CSV
dynamol init my_md     # 释放可编辑的 .gro / .top / .mdp 中文起步模板
```

### 5 行 Python SDK（挥发 → 2D 退火 → OPV 量子输运）

```python
from dynamol import Simulation, EvaporationProtocol, OPVTransportPipeline, ReplicaExchangeWorkflow

sim = Simulation("examples/opv_pm6_y6_fullatom/wet_film.gro", "examples/opv_pm6_y6_fullatom/system.top", device="auto", fast=True)
stages = sim.evaporate(EvaporationProtocol(evap_z_nm=5.6, evap_template="CF", evap_steps=1500, anneal_steps=600))
report = OPVTransportPipeline(stages["evap"].top_out, ndx="examples/opv_pm6_y6_fullatom/index.ndx", donor_group="Donor", acceptor_group="Acceptor").run(stages["anneal"].traj_out)
print(report.summary())
```

---

## 实测基准与 600 DPI 出版级图表

所有数据均源自 [`docs/VALIDATION.md`](./docs/VALIDATION.md) 可复现落盘日志（**NVIDIA RTX 5060 Ti `sm_120` + Ryzen 7 9700X**，严格对标双精度 **GROMACS 2026.3 `gmx_d`**、CUDA `gmx` 与 **ORCA 6.1.1 B3LYP/def2-SVP**）。

<p align="center">
  <img src="./docs/assets/bench_throughput_cuda.svg" width="920" alt="DynaMol v2.0.2 RTX 5060 Ti CUDA Graph 吞吐量与关键加速比" />
</p>

<p align="center">
  <img src="./docs/assets/bench_parity_accuracy.svg" width="920" alt="DynaMol v2.0.2 三层科学验证精度矩阵（L1 微积分、L2 gmx_d、L3 体相液体/HREX/DFT）" />
</p>

### 600 DPI `ecofig.style.v1` 四联实测图览

| 二元 `PM6:Y6` vs 三元 `PM6:Y6:L8-BO` + MLJ 复合（`v2.0.0`） | L3 体相液体、ORCA DFT FMO 与 CUDA `HREX → MBAR`（`v2.0.0`） |
| :---: | :---: |
| ![DynaMol v2.0.0 二元 vs 三元 OPV 基准](./docs/images/v2_0_0_binary_vs_ternary_opv.png) | ![DynaMol v2.0.0 L3 液体、FMO 与 HREX-MBAR](./docs/images/v2_0_0_l3_liquids_fmo_calibration.png) |

| 全原子显式支链 `PM6:Y6:CHCl₃` 端到端套件（`v1.20`） | PME-ML/MM 防双计护栏、多态 Graph 与 OPV IQE（`v1.16`） |
| :---: | :---: |
| ![DynaMol v1.20 全原子 OPV 基准](./docs/images/v1_20_0_fullatom_opv_benchmark.png) | ![DynaMol v1.16 实测基准](./docs/images/v1_16_0_pme_guard_polystate_opv.png) |

---

## 核心能力与就绪状态总览

| 模块能力 | 状态 | 关键标志 / 子模块 |
| :--- | :---: | :--- |
| **原生 GROMACS I/O 与工具链** | `Production` | `.gro`/`.pdb`/`.top`/`.itp`（C 预处理 + `$GMXLIB`）/ `.mdp` / `.ndx` / `.xtc`、`convert`、`make-ndx` |
| **双神谕 `f64` 与三斜全量力场** | `Production` | LJ `plain`/`shift`/`force-switch`、`DispCorr`、3D SPME、`CMAP`、`vsites2/3/4`、`LINCS`/`SETTLE`、`4 fs HMR` |
| **全 GPU 驻留 CUDA Graph 引擎** | `Production` | 8×8 空间分簇、`cuFFT`、Graph 批重放、`V-rescale`/`C-rescale`（`--anisotropic-xy`）、`sm_80..sm_120` |
| **二维薄膜与事务级原位溶剂挥发** | `Production` | Yeh–Berkowitz `3dc`、双侧 9-3 Z-墙、`--evap-z` 整分子移除、校验和原子续跑 `--resume` |
| **增强采样与自由能估计器** | `Production` | `remd`（`tremd`/`rest2`/`hrex`/`reus`）、1D/2D `WT-MetaD`、`wham`、`mbar`（`MBAR`/`BAR`/`TI`）、`ReplicaExchangeWorkflow` |
| **混合 `PME-ML/MM`（进程内 ONNX）** | `Extended` | `--external-force-onnx`（比 SHM v3 快 `1.50×`）、`--mlmm-zero-subset-charges`、PyTorch/ONIOM/ASE 适配器 |
| **OPV 形貌与量子电荷/激子输运** | `Extended` | `FmoSlaterKoster`（DFT 标定）、Thole $P^\pm$、`MLJ` 复合、`Parry2dLut` ToF kMC（提速 `28×`）、`KPM-TLT` |
| **1D Z-Slab 空间域分解** | `Preview` | 单点分区原型（`dynamol-core::dd`），暂未实现跨节点 MPI PME |

> 所有子命令均支持 `--help`（如 `dynamol run --help`、`dynamol remd --help`、`dynamol analyze --help`、`dynamol transport --help`）。完整 12 章指南见 [**中文详细说明书 (`manual.html`)**](https://yangdw2024.github.io/DynaMol/manual.html) 与 [**`docs/TUTORIAL.md`**](./docs/TUTORIAL.md)。

---

## 新手高频问题与 10 秒排错

| 现象 / 报错 | 原因与解决方法 |
| :--- | :--- |
| Windows 直接双击 `dynamol.exe` 黑框一闪而过 | 它是命令行引擎；请双击解压目录内的 **`DynaMol_QuickStart.bat`**，或在终端运行 `dynamol doctor`。 |
| `pip` / `npx` 安装后当前空目录无输入文件 | 直接运行 **`dynamol demo`**（内置零文件演示）或 **`dynamol init my_md`** 生成可编辑起步模板。 |
| 有真空层时控压把盒子 Z 轴压扁了 | 默认 3D 各向同性控压会压缩真空层；请加 **`--anisotropic-xy`** 或 **`--semiisotropic`** 锁定 $L_z$。 |
| `pip install dynamol` 报 PEP 668 错误 | 改用 `pipx install dynamol`、`uv tool install dynamol` 或 `npx @yangdw2024/dynamol`。 |
| `--external-force-pme` 提示子集残留经典电荷 | 加 `--mlmm-zero-subset-charges`（或已清零时用 `--mlmm-strict-charges`）避免静电双计。 |
| macOS 提示无法验证开发者 | 执行一次 `xattr -d com.apple.quarantine ./dynamol` 解除隔离标记即可。 |

---

## OPV 8 仓库一体化科学计算生态

- **[MolForge](https://github.com/yangdw2024/MolForge)** — AI 原生 2D/3D 分子搭建与多引擎计算编排工作台（`dynamol.run_bundle.v1`）
- **[CalChem](https://github.com/yangdw2024/CalChem)** — 纯 Rust + 动态 CUDA 量子化学引擎（产出 `opv.qc_couplings.v1` 电子耦合）
- **[WaveCraft](https://github.com/yangdw2024/WaveCraft)** — Multiwfn 波函数、ESP、原子电荷与弱相互作用出版级分析平台（`ecofig.style.v1`）
- **DynaMol**（本仓库）— 洁净室 Rust + CUDA 分子动力学、挥发退火、自由能、`PME-ML/MM` 与 `KPM-TLT` / 双极性 ToF kMC 引擎
- **[MolNova](https://github.com/yangdw2024/MolNova)** — 原生 `wgpu` 600 DPI 大体系三维分子与轨迹渲染平台（`molnova.scene.v1`）
- **[GROMACS-Studio](https://github.com/yangdw2024/GROMACS-Studio)** / **[GROMACS-GUI](https://github.com/yangdw2024/GROMACS-GUI)** — 桌面端可视化编排与实时 `telemetry.jsonl` / `.xvg` 监控工作台

---

## 治理规范、洁净室合规与学术引用

- **洁净室与治理**：绝未复制或翻译 GROMACS（`LGPL-2.1`）或 LAMMPS（`GPL-2.0`）源码。规范与审计链：[`PHYSICS_SPEC.md`](./PHYSICS_SPEC.md) · [`ACCEPTANCE_CRITERIA.md`](./ACCEPTANCE_CRITERIA.md) · [`FAILURE_LEDGER.md`](./FAILURE_LEDGER.md)（`OPEN = 0`）· [`docs/THIRD_PARTY_ATTRIBUTION.md`](./docs/THIRD_PARTY_ATTRIBUTION.md)
- **开源策略**：[MIT 协议](./LICENSE) · [CITATION.cff](./CITATION.cff) · [安全策略](./SECURITY.md) · [贡献指南](./CONTRIBUTING.md) · [行为准则](./CODE_OF_CONDUCT.md) · [更新日志](./CHANGELOG.md)
- **名称消歧**：**DynaMol（`yangdw2024/DynaMol`）**（PyPI `dynamol`、npm `@yangdw2024/dynamol`、crates.io `dynamol-cli`）与 2005 年已停更的同名 C++/Qt 化学信息学桌面工具包及同名商业商标无任何关联。

```bibtex
@software{yang2026dynamol,
  author  = {Yang, Dewu},
  title   = {DynaMol: A Clean-Room Rust and CUDA Molecular Dynamics and OPV Charge-Transport Engine},
  version = {2.0.2},
  year    = {2027},
  url     = {https://github.com/yangdw2024/DynaMol}
}
```
