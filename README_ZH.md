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

[English](README.md) | 简体中文 | [完整实战教程](docs/TUTORIAL.md) | [科学验证报告](docs/VALIDATION.md)

</div>

---

**DynaMol** 是一款基于 MIT 协议、从第一性原理洁净室独立实现的 **Rust + CUDA** 分子动力学（MD）引擎。它无需任何外部胶水脚本即可原生直读 GROMACS 拓扑与轨迹文件（`.gro` / `.top` / `.itp` / `.mdp` / `.xtc`），采用 **双精度 `f64` 双层独立参考核**（`dynamol-cpu` 邻居表核 + `dynamol-oracle` 独立 $O(N^2)$ 27 镜像暴力核）与 **全 GPU 驻留 CUDA Graph 加速后端**（`dynamol-cuda`）双轨设计，原生支持不停机非平衡溶剂蒸发、副本交换与炼金术自由能（`T-REMD` / `REST2` / `HREX` / `REUS` → `MBAR` / `WHAM`）、双向 PME 极化耦合 **ML/MM**，以及从共混形貌到器件内量子效率的 **OPV 多尺度电荷/激子输运闭环**（`KPM-TLT` + 3D 双极性 ToF kMC + `Onsager–Braun`）。

> **学术消歧说明**：**DynaMol**（`yangdw2024/DynaMol`）是从零洁净室实现的 Rust + CUDA 分子动力学与有机光伏多尺度输运引擎，与早期同名 C++ 化学信息学分子描述符库及同名音乐人无任何关联。方法学论文手稿详见 [`paper/paper.md`](paper/paper.md)。

## 基准验证与实测图览

| 全原子显式支链 PM6:Y6:CHCl₃ OPV 端到端基准 (`v1.20` · 600 DPI `ecofig.style.v1`) | PME-ML/MM 防双计护栏、多态 CUDA Graph 与 OPV 器件效率 (`v1.16`) |
| :---: | :---: |
| ![DynaMol v1.20 全原子 OPV 基准](docs/images/v1_20_0_fullatom_opv_benchmark.png) | ![DynaMol v1.16 实测基准](docs/images/v1_16_0_pme_guard_polystate_opv.png) |

| 线性标度 KPM-TLT、GPU REST2/HREX 与 PME-ML/MM (`v1.15`) | 多流并发 CUDA REMD/REUS、GPU 截断球 ML/MM 与 Peierls TLT (`v1.14`) |
| :---: | :---: |
| ![DynaMol v1.15 实测基准](docs/images/v1_15_0_kpmtlt_rest2_pmemlmm.png) | ![DynaMol v1.14 实测基准](docs/images/v1_14_0_multistream_reus_gpumlmm_tlt.png) |

---

## 核心模块全景导览（四大引擎支柱）

| 模块支柱 | 核心能力与工程亮点 |
| :--- | :--- |
| **① 通用 GROMACS 力场与 2D 薄膜物理**<br>(`dynamol-core`, `dynamol-cpu`, `dynamol-oracle`) | 完整三斜周期边界、组合规则 `1/2/3`、`[ nonbond_params ]` 成对覆盖、`plain`/`shift`/`force-switch` 截断、解析长程色散修正 `DispCorr = EnerPres`、1-4 缩放与 4 阶 B 样条 **3D SPME**（逐字对齐 GROMACS 2026.3）；谐振键、Urey–Bradley 角、正常/RB/不当/多项式(`funct=9`)二面角、**CHARMM `[ cmap ]` 双三次样条**、**`[ virtual_sites2/3/4 ]`**、位置限制、**LINCS + 解析 SETTLE**、**4 fs HMR**、V-rescale 控温与全模式 C-rescale 控压（各向同性 / XY 半各向同性 / Z 向 NPzT / 3×3 各向异性）；**Yeh–Berkowitz `3dc`** 二维偶极修正、双侧 **9-3 Z-墙** 与**事务级整分子吸收区动态溶剂蒸发**（彻底根治多段同名溶剂拓扑错位）。 |
| **② 全 GPU 驻留 CUDA Graph 后端**<br>(`dynamol-cuda`, `--features cuda`) | 8×8 棋盘格空间分簇邻居表、**CUDA Graph 批捕获/零同步重放**、`cuFFT` 倒空间、寄存器星型 + CSR 耦合 GPU LINCS、GPU SETTLE、双缓冲锁页内存异步 `.xtc`/`.dmtj` 轨迹落盘；`build.rs` 支持跨代 NVIDIA 显卡架构自动识别（`sm_80` A100、`sm_86` RTX 30系、`sm_89` RTX 40系、`sm_90` H100、`sm_120` RTX 50系）及 Windows `vswhere` 自动发现 `cl.exe`。 |
| **③ 增强采样、自由能与混合 ML/MM**<br>(`dynamol-cli`, `packaging/pypi`) | CPU 多线程与 CUDA 非阻塞多流 **`dynamol remd`**（`tremd` / `rest2` / `hrex` / `reus`）+ GPU 多态参数槽位（零重捕获 Graph 切换）+ 逐位精确断点续跑 + 轨迹解复用（`--demux-out`）；CPU/CUDA **1D & 2D 良温元动力学（WT-MetaD）**；**`dynamol wham`** 与 **`dynamol mbar`**（`MBAR`/`BAR`/`TI` 及重叠矩阵 $O_{ij}$）；**SHM ABI v3 + 进程内零依赖 ONNX C-ABI (`--external-force-onnx`)** 混合 ML/MM（GPU 环境截断球减少 `95.3%` D2H 拷贝、防双计护栏、SPME 双向极化反作用力与交叉维里、PyTorch / ONNX / Subtractive ONIOM / Link-Atom / ASE 适配器）。 |
| **④ 有界内存流式分析与 OPV 器件输运**<br>(`dynamol analyze`, `dynamol transport`) | 分块流式读取超大 `.xtc`/`.dmtj`（210 帧 8.4 万原子峰值内存从 `545.8 MiB` 降至 **`162.5 MiB`**），一键导出 Origin 可直接绘图的 9 类 CSV；内置 3D 体素相纯度、给受体界面比表面积 `S/V`、$\pi$-$\pi$ 三维贯通率、**VOTCA-XTP 亚分子 Thole 极化环境 ($P^\pm$)**、线性标度 **Chebyshev KPM 瞬态局域化理论 (`KPM-TLT`)** $\mu_{\text{TLT}}(T)$ 与光学电导率 $\sigma_1(\hbar\omega)$、多镜像 $2R_0$ $\kappa^2$ 激子扩散 $L_D$、**3D 双极性渡越时间 (ToF) kMC**、**Onsager–Braun 器件 IQE** 及 `CalChem` 量化电子耦合无缝桥接。 |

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

---

## 快速开始

### 方式一：GitHub Releases 绿色预编译包（免安装 Rust / Python / Node.js）

前往 [GitHub Releases（最新版）](https://github.com/yangdw2024/DynaMol/releases/latest) 下载对应操作系统的压缩包，解压即用（内置 `examples/` 示例体系与 `SHA256SUMS.txt`）：

| 系统平台 | 预编译包文件名 | 启动验证 |
| :--- | :--- | :--- |
| **Windows (x64 · CUDA 12 GPU)** | `dynamol-windows-x86_64-cuda.zip` | `.\dynamol.exe --version` *(内置 `cudart`/`cufft` DLL，免装 CUDA Toolkit)* |
| **Windows (x64 · 多核 CPU)** | `dynamol-windows-x86_64-cpu.zip` | `.\dynamol.exe --version` |
| **Linux (x64 · CUDA 12 GPU)** | `dynamol-linux-x86_64-cuda.tar.gz` | `./dynamol --version` *(内置 `$ORIGIN/lib` CUDA 运行库)* |
| **Linux (x64 · 多核 CPU)** | `dynamol-linux-x86_64-cpu.tar.gz` | `./dynamol --version` |
| **macOS (Apple Silicon)** | `dynamol-macos-arm64-cpu.tar.gz` | `./dynamol --version` |
| **macOS (Intel)** | `dynamol-macos-x86_64-cpu.tar.gz` | `./dynamol --version` |

> **自动 GPU 探测与国内加速提示**：使用下面 `npx` / `pip` 启动器时，会自动检测本机 NVIDIA 显卡优先拉取 `-cuda` 包，缺失驱动时自动清理并平滑降级至多核 `-cpu` 版（支持 `DYNAMOL_VARIANT=auto|cuda|cpu` 或 `DYNAMOL_ACCEL` 显式覆写）；直连 GitHub 较慢可在下载链接前加社区镜像前缀（如 `https://ghfast.top/`）。

### 方式二：npm / npx 一键运行（自动 SHA-256 校验拉取原生二进制）

```bash
npx @yangdw2024/dynamol --version
npx @yangdw2024/dynamol --help
```

### 方式三：PyPI 安装（命令行启动器 + 高阶 Python OPV 与 ML/MM SDK）

```bash
pip install -U dynamol
dynamol --version
```

或直接在浏览器零安装运行（Google Colab 免费 T4 GPU，3 分钟跑通全原子蒸发与输运闭环）：**[一键打开 Colab Notebook](https://colab.research.google.com/github/yangdw2024/DynaMol/blob/main/notebooks/DynaMol_OPV_Quickstart_Colab.ipynb)**。

*(Debian 12 / Ubuntu 24.04 / Homebrew macOS 等受 PEP 668 保护的系统，请使用 `pipx install dynamol` 或 `uv tool install dynamol`)*

### 方式四：源码编译（自定义架构或本地开发）

```bash
# 纯 CPU 双精度参考版编译与全套测试
cargo test --release --workspace --exclude dynamol-cuda --locked
cargo build --release -p dynamol-cli --locked

# 开启 NVIDIA CUDA GPU 加速（自动识别本机 GPU sm_* 架构，无需手动进入 vcvars64 终端）
cargo build --release -p dynamol-cli --features cuda --locked
```

---

## 60 秒开箱实测（均基于仓库自带 `examples/`，直接复制可跑）

```bash
# 1. 高倾斜三斜盒单点力场求值（输出势能、逐原子力与维里张量）
dynamol point cpu examples/dimer.lj

# 2. 带电荷柔性分子混合体系全力场 MD（SPME + 色散修正 + V-rescale 控温 + 导出 .xtc 轨迹与检查点）
dynamol run --device cpu \
  --gro examples/quickstart/frame.gro \
  --top examples/quickstart/system.top \
  --mdp examples/quickstart/md.mdp \
  --steps 50 --stride 10 \
  --traj-out .cache/tmp/quick.xtc \
  --checkpoint-out .cache/tmp/quick.cpt

# 3. 流式轨迹分析并导出 Origin 科研绘图 CSV 表
dynamol analyze .cache/tmp/quick.xtc \
  --top examples/quickstart/system.top \
  --z-bins 15 --rdf-rmax 1.0 --rdf-bins 40 \
  --csv-dir .cache/tmp/quick_csv

# 4. 多线程温度副本交换（T-REMD，3 温度副本并发采样）
dynamol remd --mode tremd --device cpu \
  --gro examples/quickstart/frame.gro \
  --top examples/quickstart/system.top \
  --temps 300,330,360 --steps 50 --exchange-every 10 --threads 3

# 5. 跨仓标准包校验与一键执行（无缝消费 MolForge v0.12+ / GROMACS-Studio v0.4+ 导出的 dynamol.run_bundle.v1）
# dynamol inspect-bundle ./opv_bundle
# dynamol run-bundle ./opv_bundle --device cuda --fast --analyze --transport
```

进阶 OPV 薄膜动态溶剂蒸发、REST2/HREX → MBAR 自由能与 PyTorch/ONNX 混合 ML/MM 完整流程请阅读 [**`docs/TUTORIAL.md`**](docs/TUTORIAL.md)。

---

## 常见错误与排错速查

| 现象 / 报错 | 原因与解决方法 |
| :--- | :--- |
| 运行 `--device cuda` 提示 `requires building with --features cuda` | GitHub Releases / `pip` / `npx` 预编译包为免 CUDA 驱动依赖的通用 `f64` CPU 版。请在本机或超算节点安装 CUDA Toolkit 后执行 `cargo build --release -p dynamol-cli --features cuda`，并将生成的可执行文件路径设入 `DYNAMOL_BIN` 或 `PATH`。 |
| 在登录节点为其他型号 GPU 计算节点交叉编译 CUDA | 编译前设置目标架构环境变量，例如 `DYNAMOL_CUDA_ARCH=sm_80,sm_89,sm_90`。 |
| Linux/macOS 执行 `pip install` 报 `externally-managed-environment` | 触发系统 Python PEP 668 保护；请使用 `npx @yangdw2024/dynamol`、`pipx install dynamol` 或 `uv tool install dynamol`。 |
| 开启 `--external-force-pme` 时提示子集残留经典电荷警告 | ML 区域若保留经典点电荷会与 PME 极化场产生静电双计；请加上 `--mlmm-zero-subset-charges` 自动清零并重算 `e_self`。 |
| 开启 `--3dc` 或 `--z-walls` 时三斜盒报错 | 二维薄膜几何要求 $\mathbf{c}$ 轴垂直于 XY 平面（`cx = cy = 0`，允许六方平面倾斜 `bx != 0`），且不可同时开启 `--anisotropic`。 |
| macOS 首次运行 `./dynamol` 提示无法验证开发者 | 执行一次 `xattr -d com.apple.quarantine ./dynamol` 解除下载隔离标记即可。 |

---

## 生态边界与分工

- **DynaMol**（本仓库）：洁净室 Rust + CUDA 经典分子动力学、增强采样自由能、混合 ML/MM 与 OPV 薄膜蒸发/输运计算引擎。
- [**GROMACS-Studio**](https://github.com/yangdw2024/GROMACS-Studio) / [**GROMACS-GUI**](https://github.com/yangdw2024/GROMACS-GUI)：桌面端 MD 编排工作台，原生支持 `dynamol.run_bundle.v1` 打包与 `dynamol.telemetry.v1` / `.xvg` 实时监控。
- [**CalChem**](https://github.com/yangdw2024/CalChem)：原生 Rust/CUDA 量子化学求解器（可直接与 `DynaMolEngine.import_qc_couplings` 对接计算电子转移积分 $V_{ij}$）。
- [**MolForge**](https://github.com/yangdw2024/MolForge)：AI 原生 2D/3D 分子搭建与多引擎计算编排工作台。
- [**MolNova**](https://github.com/yangdw2024/MolNova)：纯原生 `wgpu` 大体系三维分子与 `.gro` / `.pdb` / `.xtc` 轨迹渲染平台。
- [**WaveCraft**](https://github.com/yangdw2024/WaveCraft)：面向 Multiwfn 3.8 的波函数、ESP 静电势与弱相互作用出版级分析工作台。

## 已知边界与局限

1. **单卡驻留与副本并行范围**：当前 `dynamol-cuda` 专注于单卡全驻留极速积分（16 GB 显存实测至 15.8 万原子）与单卡多流副本交换并行，暂未实现跨节点多卡 MPI 空间域分解。
2. **二维平板盒几何约束**：完整三维约化三斜盒在 CPU 与 CUDA 上均全量支持；开启 `--3dc` 或 `--z-walls` 时要求 `cx = cy = 0`。
3. **力场模型边界**：暂不支持经典 Drude 振子极化力场与用户自定义表格样条势（体系极化环境效应在后处理 `transport --polarizable` 中通过亚分子 Thole 自洽偶极实现）。

## 洁净室合规、治理规范与引用

- **洁净室声明**：DynaMol 绝未复制或逐行翻译 GROMACS（`LGPL-2.1`）或 LAMMPS（`GPL-2.0`）源码，所有数值算法均依据公开学术文献与 [`PHYSICS_SPEC.md`](PHYSICS_SPEC.md) 用 Rust/CUDA 独立推导实现（详见 [`docs/THIRD_PARTY_ATTRIBUTION.md`](docs/THIRD_PARTY_ATTRIBUTION.md)）。
- **科学治理文档**：[`PHYSICS_SPEC.md`](PHYSICS_SPEC.md) · [`ACCEPTANCE_CRITERIA.md`](ACCEPTANCE_CRITERIA.md) · [`FAILURE_LEDGER.md`](FAILURE_LEDGER.md) (`OPEN = 0`) · [`docs/VALIDATION.md`](docs/VALIDATION.md)
- **开源信任文件**：[MIT License](LICENSE) · [引用元数据 (`CITATION.cff`)](CITATION.cff) · [安全策略](SECURITY.md) · [贡献指南](CONTRIBUTING.md) · [行为准则](CODE_OF_CONDUCT.md) · [更新日志](CHANGELOG.md)

## 名称与检索消歧（Name & Registry Disambiguation）

**DynaMol（`yangdw2024/DynaMol`）** 是面向有机光电多尺度形貌/器件物理与极化 ML/MM 的现代 Rust + CUDA 分子动力学开源底座（官方分发标识：PyPI `dynamol`、npm `@yangdw2024/dynamol`），与 2005 年已停止维护的早期同名 C++/Qt 化学信息学桌面工具包及同名音乐人/商业商标无任何关联。学术引用请使用本仓库根目录 `CITATION.cff` 与 `paper/paper.md`。
