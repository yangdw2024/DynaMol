<div align="center">

# DynaMol

**面向有机光伏（OPV）薄膜溶剂蒸发、自由能采样与混合 ML/MM 的洁净室 Rust + CUDA 经典分子动力学引擎**

[![CI](https://github.com/yangdw2024/DynaMol/actions/workflows/ci.yml/badge.svg)](https://github.com/yangdw2024/DynaMol/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yangdw2024/DynaMol/blob/main/notebooks/DynaMol_OPV_Quickstart_Colab.ipynb)
[![PyPI](https://img.shields.io/pypi/v/dynamol.svg)](https://pypi.org/project/dynamol/)
[![npm](https://img.shields.io/npm/v/@yangdw2024/dynamol.svg)](https://www.npmjs.com/package/@yangdw2024/dynamol)
[![Crates.io](https://img.shields.io/crates/v/dynamol-cli.svg)](https://crates.io/crates/dynamol-cli)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yangdw2024/DynaMol?style=flat-square&color=2563eb&label=Release)](https://github.com/yangdw2024/DynaMol/releases)
[![Website](https://img.shields.io/badge/Website-Live_Portal-2563eb?style=flat-square&logo=githubpages&logoColor=white)](https://yangdw2024.github.io/DynaMol/)
[![Platform](https://img.shields.io/badge/platform-Windows_%7C_macOS_%7C_Linux_%7C_CUDA-475569?style=flat-square)](https://github.com/yangdw2024/DynaMol/releases)

[English](README.md) | 简体中文 | [**在线薄膜蒸发沙盒与命令生成器（免安装）**](https://yangdw2024.github.io/DynaMol/demo.html) | [**中文详细说明书 (`manual.html`)**](https://yangdw2024.github.io/DynaMol/manual.html) | [零基础实战教程](docs/TUTORIAL.md) | [科学验证报告](docs/VALIDATION.md)

</div>

---

**DynaMol** 是一款基于 MIT 协议、从第一性原理洁净室独立实现的 **Rust + CUDA** 分子动力学（MD）引擎。它无需预编译二进制 `.tpr` 或外部胶水脚本即可原生直读 GROMACS 拓扑与轨迹文件（`.gro` / `.top` / `.itp` / `.mdp` / `.ndx` / `.xtc`），采用 **双精度 `f64` 双层独立参考核**（`dynamol-cpu` 多核 AVX2 邻居表核 + `dynamol-oracle` 独立 $O(N^2)$ 27 镜像暴力核）与 **全 GPU 驻留 CUDA Graph 加速后端**（`dynamol-cuda`）双轨设计，原生支持不停机原位溶剂挥发（`--evap-z`）、副本交换与炼金术自由能（`T-REMD` / `REST2` / `HREX` / `REUS` → `MBAR` / `WHAM`）、双向 PME 极化耦合 **ML/MM**，以及从共混形貌到器件内量子效率的 **OPV 多尺度电荷/激子输运闭环**（`FMO Slater–Koster` + `KPM-TLT` + 3D 双极性 ToF kMC + `Onsager–Braun`）。

> **新手零门槛上手承诺**：无论你是解压便携包（Windows 双击 **`DynaMol_QuickStart.bat`**）还是通过 `pip` / `npx` 安装，在**任何空文件夹**下只需输入 **`dynamol doctor`**（体检 CPU/CUDA）→ **`dynamol demo`**（5 秒免文件跑通真实 MD + 导出 Origin CSV）→ **`dynamol init my_md`**（一键生成可编辑的 `.gro`/`.top`/`.mdp` 中文起步模板），无需提前准备任何文件即可跑通全链路！
>
> **学术消歧说明**：**DynaMol**（`yangdw2024/DynaMol`）是从零洁净室实现的 Rust + CUDA 分子动力学与有机光伏多尺度输运引擎，与早期同名 C++ 化学信息学分子描述符库及同名音乐人无任何关联。方法学论文手稿详见 [`paper/paper.md`](paper/paper.md)。

## 基准验证与实测图览

| 全原子二元 `PM6:Y6` vs 三元 `PM6:Y6:L8-BO` + MLJ 复合（`v2.0.0` · 600 DPI） | L3 体相液体、ORCA DFT FMO 与 CUDA `HREX -> MBAR`（`v2.0.0` · 600 DPI） |
| :---: | :---: |
| ![DynaMol v2.0.0 二元 vs 三元 OPV 基准](docs/images/v2_0_0_binary_vs_ternary_opv.png) | ![DynaMol v2.0.0 L3 液体、FMO 与 HREX-MBAR](docs/images/v2_0_0_l3_liquids_fmo_calibration.png) |

| 全原子显式支链 PM6:Y6:CHCl₃ OPV 端到端基准 (`v1.20` · 600 DPI `ecofig.style.v1`) | PME-ML/MM 防双计护栏、多态 CUDA Graph 与 OPV 器件效率 (`v1.16`) |
| :---: | :---: |
| ![DynaMol v1.20 全原子 OPV 基准](docs/images/v1_20_0_fullatom_opv_benchmark.png) | ![DynaMol v1.16 实测基准](docs/images/v1_16_0_pme_guard_polystate_opv.png) |

---

## 30 秒零门槛快速开始（五种安装渠道任选）

### 渠道一：GitHub Releases 绿色便携包（免安装 Rust / Python / Node.js / CUDA Toolkit）

前往 [GitHub Releases（最新版）](https://github.com/yangdw2024/DynaMol/releases/latest) 下载对应操作系统的压缩包并解压（内置 `examples/` 示例体系、`docs/manual.html` 离线中文说明书与一键启动脚本）：

| 系统平台 | 预编译包文件名 | 开箱启动方式 |
| :--- | :--- | :--- |
| **Windows (x64 · CUDA 12 GPU)** | `dynamol-windows-x86_64-cuda.zip` | 解压后双击 **`DynaMol_QuickStart.bat`**，或在终端运行 `.\dynamol.exe doctor` *(已内置 `cudart`/`cufft` DLL)* |
| **Windows (x64 · 多核 CPU)** | `dynamol-windows-x86_64-cpu.zip` | 解压后双击 **`DynaMol_QuickStart.bat`**，或在终端运行 `.\dynamol.exe doctor` |
| **Linux (x64 · CUDA 12 GPU)** | `dynamol-linux-x86_64-cuda.tar.gz` | `./start_dynamol.sh` 或 `./dynamol doctor` *(已内置 `$ORIGIN/lib` CUDA 运行库)* |
| **Linux (x64 · 多核 CPU)** | `dynamol-linux-x86_64-cpu.tar.gz` | `./start_dynamol.sh` 或 `./dynamol doctor` |
| **macOS (Apple Silicon / Intel)** | `dynamol-macos-<arm64\|x86_64>-cpu.tar.gz` | `./start_dynamol.sh` 或 `./dynamol doctor` |

### 渠道二：PyPI 安装（命令行启动器 + 5 行高阶 Python OPV / ML-MM SDK）

```bash
pip install -U dynamol
# Ubuntu 24.04 / Debian 12 / macOS Homebrew 等 PEP 668 受保护环境请用：
# pipx install dynamol   或   uv tool install dynamol

dynamol doctor
dynamol demo
```

安装后即可直接使用 5 行面向对象 Python SDK 串联“能量最小化 → 原位氯仿挥发 → 2D 锁定真空层退火 → FMO `KPM-TLT` 迁移率与双极性 ToF kMC”：

```python
from dynamol import Simulation, EvaporationProtocol, OPVTransportPipeline

sim = Simulation("examples/opv_pm6_y6_fullatom/wet_film.gro", "examples/opv_pm6_y6_fullatom/system.top", device="auto", fast=True)
stages = sim.evaporate(EvaporationProtocol(evap_z_nm=5.6, evap_template="CF", evap_steps=1500, anneal_steps=600))
report = OPVTransportPipeline(stages["evap"].top_out, ndx="examples/opv_pm6_y6_fullatom/index.ndx", donor_group="Donor", acceptor_group="Acceptor").run(stages["anneal"].traj_out)
print(report.summary())
```

### 渠道三：npm / `npx` 免配置即跑（自动探测 NVIDIA GPU + SHA-256 校验）

```bash
npx @yangdw2024/dynamol doctor
npx @yangdw2024/dynamol demo
```

### 渠道四：Homebrew（macOS / Linux）与浏览器零安装体验

```bash
brew install --formula https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol.rb
dynamol doctor
```

不想在本地装任何软件？直接点开 **[在线薄膜蒸发沙盒与命令生成器](https://yangdw2024.github.io/DynaMol/demo.html)** 或 **[Google Colab 免费 T4 GPU Notebook](https://colab.research.google.com/github/yangdw2024/DynaMol/blob/main/notebooks/DynaMol_OPV_Quickstart_Colab.ipynb)** 即可在浏览器体验。

### 渠道五：源码编译（超算集群特定架构或二次开发）

```bash
# 纯 CPU 双精度参考版编译与测试
cargo test --release --workspace --exclude dynamol-cuda --locked
cargo build --release -p dynamol-cli --locked

# 开启 NVIDIA CUDA GPU 加速（自动识别本机 sm_80..sm_120 架构，Windows 自动通过 vswhere 定位 cl.exe）
cargo build --release -p dynamol-cli --features cuda --locked
```

---

## 空文件夹 60 秒实操五步曲（任意目录下直接复制可跑）

```bash
# 1. 环境体检 + 内置双精度三斜盒力场自检
dynamol doctor

# 2. 免文件一键演示：在 ./dynamol_demo_output/ 跑完 MD 并导出 9 张 Origin 绘图 CSV
dynamol demo

# 3. 释放可修改的 GROMACS 起步模板（.gro / .top / .mdp + 中文说明）到 ./my_first_md/
dynamol init my_first_md

# 4. 运行分子动力学（--device auto 有 N 卡自动用 CUDA GPU，无卡自动用多核 CPU）
dynamol run --device auto \
  --gro my_first_md/frame.gro \
  --top my_first_md/system.top \
  --mdp my_first_md/md.mdp \
  --steps 100 --stride 10 \
  --traj-out my_first_md/out/quick.xtc \
  --checkpoint-out my_first_md/out/quick.cpt

# 5. 流式轨迹分析（导出 RDF / Z 密度 CSV）并转换为三维可视化 PDB（供 MolNova / VMD 播放）
dynamol analyze my_first_md/out/quick.xtc --top my_first_md/system.top --csv-dir my_first_md/out/csv
dynamol export my_first_md/out/quick.xtc --out my_first_md/out/vis --format pdb --gro my_first_md/frame.gro --top my_first_md/system.top
```

*(所有子命令均支持 `--help` 查看详细分类参数与示例，例如 `dynamol run --help`、`dynamol analyze --help`、`dynamol transport --help`；完整入门与自有分子准备流程请查阅 [**中文详细说明书 `manual.html`**](https://yangdw2024.github.io/DynaMol/manual.html) 或 [**`docs/TUTORIAL.md`**](docs/TUTORIAL.md)。)*

---

## 核心模块全景导览（四大引擎支柱）

| 模块支柱 | 核心能力与工程亮点 |
| :--- | :--- |
| **① 通用 GROMACS 力场与 2D 薄膜物理**<br>(`dynamol-core`, `dynamol-cpu`, `dynamol-oracle`) | 完整三斜周期边界、组合规则 `1/2/3`、`[ nonbond_params ]` 成对覆盖、`plain`/`shift`/`force-switch` 截断、解析长程色散修正 `DispCorr = EnerPres`、1-4 缩放与 4 阶 B 样条 **3D SPME**（对齐 GROMACS 2026.3）；谐振键、Urey–Bradley 角、正常/RB/不当/多项式(`funct=9`)二面角、**CHARMM `[ cmap ]` 双三次样条**、**`[ virtual_sites2/3/4 ]`**、位置限制、**LINCS + 解析 SETTLE**、**4 fs HMR**、V-rescale 控温与全模式 C-rescale 控压（含锁定 $L_z$ 的二维面内 **`--anisotropic-xy`**）；**Yeh–Berkowitz `3dc`** 二维偶极修正、双侧 **9-3 Z-墙** 与**事务级整分子吸收区动态溶剂蒸发**（彻底根治多段同名溶剂拓扑错位）。 |
| **② 全 GPU 驻留 CUDA Graph 后端**<br>(`dynamol-cuda`, `--features cuda`) | 8×8 棋盘格空间分簇邻居表、**CUDA Graph 批捕获/零同步重放**、`cuFFT` 倒空间、寄存器星型 + CSR 耦合 GPU LINCS、GPU SETTLE、双缓冲锁页内存异步 `.xtc`/`.dmtj` 轨迹落盘；`build.rs` 支持跨代 NVIDIA 显卡架构自动识别（`sm_80` A100、`sm_86` RTX 30系、`sm_89` RTX 40系、`sm_90` H100、`sm_120` RTX 50系）及 Windows `vswhere` 自动发现 `cl.exe`。 |
| **③ 增强采样、自由能与混合 ML/MM**<br>(`dynamol-cli`, `packaging/pypi`) | CPU 多线程与 CUDA 非阻塞多流 **`dynamol remd`**（`tremd` / `rest2` / `hrex` / `reus`）+ GPU 多态参数槽位（零重捕获 Graph 切换）+ 逐位精确断点续跑 + 轨迹解复用（`--demux-out`）；CPU/CUDA **1D & 2D 良温元动力学（WT-MetaD）**；**`dynamol wham`** 与 **`dynamol mbar`**（`MBAR`/`BAR`/`TI` 及重叠矩阵 $O_{ij}$）；**SHM ABI v3 + 进程内零依赖 ONNX C-ABI (`--external-force-onnx`)** 混合 ML/MM（GPU 环境截断球减少 `95.3%` D2H 拷贝、防双计护栏、SPME 双向极化反作用力与交叉维里、PyTorch / ONNX / Subtractive ONIOM / Link-Atom / ASE 适配器）。 |
| **④ 有界内存流式分析与 OPV 器件输运**<br>(`dynamol analyze`, `dynamol transport`) | 分块流式读取超大 `.xtc`/`.dmtj`（210 帧 8.4 万原子峰值内存仅 **`162.5 MiB`**），一键导出 Origin 可直接绘图的 9 类 CSV；内置 3D 体素相纯度、给受体界面比表面积 `S/V`、$\pi$-$\pi$ 贯通率、**前线轨道节面相位耦合 (`FmoSlaterKoster`)**、**亚分子 Thole 极化环境 ($P^\pm$)**、分频量子-经典 **Chebyshev KPM 瞬态局域化理论 (`KPM-TLT`)** $\mu_{\text{TLT}}(T)$ 与光学电导率 $\sigma_1(\hbar\omega)$、`Parry2dLut` 阴阳极镜像电荷 **3D 双极性 ToF kMC**、**Onsager–Braun 器件 IQE** 及 `CalChem` 量化电子耦合无缝桥接。 |

---

## 科学验证摘要

DynaMol 严格执行**“开发、独立物理审计、自动化数值裁决”三权分立**（`L1` 微积分有限差分 + `L2` GROMACS 2026.3 跨引擎基准 + `L3` 系综统计）。完整误差矩阵与复现命令请查阅 [**`docs/VALIDATION.md`**](docs/VALIDATION.md)。

| 验证维度 | 权威外部 / 解析基准 | 实测精度与性能 |
| :--- | :--- | :--- |
| 双后端单点严格对齐（`dynamol-cpu` vs $O(N^2)$ `dynamol-oracle`） | 独立 27 镜像暴力双精度参考核（`S2_TRICLINIC_256` 高倾斜盒） | 最大逐原子力差 **`4.66e-15 kJ/(mol·nm)`**（门槛 `< 1e-12`） |
| 解析力与仿射盒微扰维里张量（SPME / CMAP / MetaD / ML-MM） | 高阶中心有限差分（`h = 1e-6..1e-5 nm`） | 全物理项相对误差 **`6.39e-12` – `4.29e-8`** |
| 跨引擎单点能量、力与维里（1-4 Ewald / 软核炼金术 FEP） | **GROMACS 2026.3 双精度版 (`gmx_d`)** | 1-4 Ewald `ΔE = 5.16e-10 kJ/mol`；软核 FEP **`< 6.4e-7 kJ/mol`** |
| 自由能求解器（`dynamol wham` & `dynamol mbar`） | **`gmx_d wham`** 与 **`gmx_d bar`** | WHAM `RMSE = 0.0054 kJ/mol`；BAR 误差 **`7.45e-7 kJ/mol`** |
| 运动体系 PME-ML/MM NVE 守恒与 $\Delta t^2$ 二阶收敛阶 | 辛积分步长减半测试（`dt`, `dt/2`, `dt/4`） | 收敛比 **`5.82× / 4.51×`**；CUDA `f64` 动量漂移 **`4.44e-14`** |
| 10 万原子 LJ 与 83,930 原子 `PM6:NFA-A:NFA-B` GPU 吞吐（RTX 5060 Ti） | GROMACS 2026.3 CUDA (`sm_120`) | 100k LJ **`241 ns/day`**（领先 18–21.5%）；OPV 4 fs HMR **`145.70 ns/day`** |
| `v1.18.0` OPV 共轭核心端到端实测（[`verify_v1_18_opv_e2e.py`](verification/verify_v1_18_opv_e2e.py)） | RTX 5060 Ti `sm_120`（无侧链核心、`1.0 ps` 加速挥发） | `rel_du = 2.00e-15`；挥发 `165.42 ns/day`（跳过 `77.5%` D2H）；`Parry2dLut` Stage 4 **`4.89 s`**（提速 **`28×`**） |
| `v1.19.0` FMO 对标 DFT 与体相液体 L3（[`verify_fmo_vs_dft.py`](verification/verify_fmo_vs_dft.py)、[`verify_l3_bulk_liquids.py`](verification/verify_l3_bulk_liquids.py)） | **ORCA 6.1.1 B3LYP/def2-SVP** 与 **GROMACS 2026.3 CUDA** | 乙烯/噻吩 FMO **`R = 0.9999 / 0.9977`**（噻吩 `1.60 Å` 节面零点零偏差）；TIP3P **`0.18%`** 与 `CHCl3` **`1.26%`** NPT 密度对齐 |
| `v1.20.0` 全原子显式支链 PM6:Y6:CHCl₃ 基准套件（[`examples/opv_pm6_y6_fullatom/`](examples/opv_pm6_y6_fullatom/)） | RTX 5060 Ti `sm_120`（`3,512` 显式原子、GROMACS `index.ndx`） | 挥发 **`176.8 ns/day`**（移出 `80` 氯仿，`max \|Δq\| = 6.1e-16 e`）；2D 退火 **`103.7 ns/day`**（`Lz` 零漂移）；`--ndx` FMO TLT+kMC **`6.68 s`**（`μ_h/μ_e = 1.67`） |
| `v2.0.0` 二元 vs 三元 OPV、MLJ 复合与 CUDA `HREX -> MBAR`（[`run_opv_binary_vs_ternary_benchmark.py`](verification/run_opv_binary_vs_ternary_benchmark.py)、[`verify_l3_bulk_liquids.py`](verification/verify_l3_bulk_liquids.py)） | RTX 5060 Ti `sm_120` 与 **GROMACS 2026.3 CUDA** | TIP3P **`0.90%`** / `CHCl3` **`2.34%`** NPT 密度对齐；CUDA `HREX -> MBAR` 甲烷 `ΔG_hyd =` **`+10.71 ± 0.85 kJ/mol`**（`24.98 s`，零重叠警告）；二元/三元 `3,512` 原子 MLJ TLT+kMC **`6.75 s / 5.07 s`**（已修复 `[FL-009]` 与 `[FL-010]`） |

---

## 新手高频问题与排错速查

| 现象 / 报错 | 原因与一秒解决方法 |
| :--- | :--- |
| Windows 直接双击 `dynamol.exe` 窗口一闪而过 | `dynamol` 是命令行计算引擎；请双击解压目录中的 **`DynaMol_QuickStart.bat`**，或在终端中运行 `dynamol doctor` / `dynamol --help`。 |
| 用 `pip` / `npx` 安装后当前空目录没有输入文件 | 直接运行 **`dynamol demo`**（内置零文件自包含 MD + CSV 演示）或 **`dynamol init my_md`**（一键生成可编辑的 `.gro`/`.top`/`.mdp` 起步模板）。 |
| 自建 CPU 编译版运行 `--device cuda` 报错 | 官方 `-cuda` 预编译包与 `pip` / `npx` 自动下载器已自带 CUDA GPU 支持；若不确定当前二进制版本，运行 **`dynamol doctor`** 查看 `CUDA Compiled` 状态，或用 `--device auto` 自动选择。 |
| 薄膜有真空层时控压把盒子 Z 轴压扁了 | 默认 3D 各向同性控压会压缩真空层；有顶部真空层（`--z-walls --3dc`）做退火时，请加上 **`--anisotropic-xy`** 或 **`--semiisotropic`**（仅弛豫 XY 面积并严格锁定 $L_z$）。 |
| Linux / macOS 执行 `pip install` 报 `externally-managed-environment` | 系统 Python 启用了 PEP 668 保护；请使用 `pipx install dynamol`、`uv tool install dynamol` 或 `npx @yangdw2024/dynamol`。 |
| 开启 `--external-force-pme` 提示子集残留经典电荷警告 | ML 区域若保留经典点电荷会与 PME 极化场产生静电双计；加上 `--mlmm-zero-subset-charges` 即可自动清零并重算自能。 |
| macOS 首次运行 `./dynamol` 提示无法验证开发者 | 执行一次 `xattr -d com.apple.quarantine ./dynamol` 解除下载隔离标记即可。 |

---

## 生态边界与分工

- **DynaMol**（本仓库）：洁净室 Rust + CUDA 经典分子动力学、增强采样自由能、混合 ML/MM 与 OPV 薄膜蒸发/输运计算引擎。
- [**GROMACS-Studio**](https://github.com/yangdw2024/GROMACS-Studio) / [**GROMACS-GUI**](https://github.com/yangdw2024/GROMACS-GUI)：桌面端可视化 MD 编排工作台，原生支持 `dynamol.run_bundle.v1` 打包与 `dynamol.telemetry.v1` / `.xvg` 实时监控。
- [**CalChem**](https://github.com/yangdw2024/CalChem)：原生 Rust/CUDA 量子化学求解器（可直接与 `dynamol transport --qc-couplings` 对接计算第一性原理电子转移积分 $J_{ij}$）。
- [**MolForge**](https://github.com/yangdw2024/MolForge)：AI 原生 2D/3D 分子搭建与多引擎计算编排工作台。
- [**MolNova**](https://github.com/yangdw2024/MolNova)：纯原生 `wgpu` 大体系三维分子与 `.gro` / `.pdb` / `.xtc` 轨迹 600 DPI 渲染平台。
- [**WaveCraft**](https://github.com/yangdw2024/WaveCraft)：面向 Multiwfn 3.8 / 2026.12 的波函数、ESP 静电势、原子电荷与弱相互作用出版级分析工作台。

## 已知边界与局限

1. **单卡驻留与副本并行范围**：当前 `dynamol-cuda` 专注于单卡全驻留极速积分（16 GB 显存实测至 15.8 万原子）与单卡多流副本交换并行，暂未实现跨节点多卡 MPI 空间域分解。
2. **二维平板盒几何约束**：完整三维约化三斜盒在 CPU 与 CUDA 上均全量支持；开启 `--3dc` 或 `--z-walls` 时要求 $\mathbf{c}$ 轴垂直于 XY 平面（`cx = cy = 0`）。
3. **力场模型边界**：暂不支持经典 Drude 振子极化力场与用户自定义表格样条势（体系极化环境效应在后处理 `transport --polarizable` 中通过亚分子 Thole 自洽偶极实现）。

## 洁净室合规、治理规范与引用

- **洁净室声明**：DynaMol 绝未复制或逐行翻译 GROMACS（`LGPL-2.1`）或 LAMMPS（`GPL-2.0`）源码，所有数值算法均依据公开学术文献与 [`PHYSICS_SPEC.md`](PHYSICS_SPEC.md) 用 Rust/CUDA 独立推导实现（详见 [`docs/THIRD_PARTY_ATTRIBUTION.md`](docs/THIRD_PARTY_ATTRIBUTION.md)）。
- **科学治理文档**：[`PHYSICS_SPEC.md`](PHYSICS_SPEC.md) · [`ACCEPTANCE_CRITERIA.md`](ACCEPTANCE_CRITERIA.md) · [`FAILURE_LEDGER.md`](FAILURE_LEDGER.md) (`OPEN = 0`) · [`docs/VALIDATION.md`](docs/VALIDATION.md)
- **开源信任文件**：[MIT License](LICENSE) · [引用元数据 (`CITATION.cff`)](CITATION.cff) · [安全策略](SECURITY.md) · [贡献指南](CONTRIBUTING.md) · [行为准则](CODE_OF_CONDUCT.md) · [更新日志](CHANGELOG.md)

## 名称与检索消歧（Name & Registry Disambiguation）

**DynaMol（`yangdw2024/DynaMol`）** 是面向有机光电多尺度形貌/器件物理与极化 ML/MM 的现代 Rust + CUDA 分子动力学开源底座（官方分发标识：PyPI `dynamol`、npm `@yangdw2024/dynamol`），与 2005 年已停止维护的早期同名 C++/Qt 化学信息学桌面工具包及同名音乐人/商业商标无任何关联。学术引用请使用本仓库根目录 `CITATION.cff` 与 `paper/paper.md`。
