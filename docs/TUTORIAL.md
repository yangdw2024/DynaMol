# DynaMol 零基础完整实战说明书（从空文件夹 60 秒上手到 OPV 薄膜挥发、自由能与混合 ML/MM）

> **在线交互资源（免安装，浏览器点开即用）**
> - **[在线薄膜蒸发沙盒与零门槛命令生成器 (`demo.html`)](https://yangdw2024.github.io/DynaMol/demo.html)**：实时拖动蒸发高度、温度、步长滑块看 2D 薄膜溶剂挥发动画，自动拦截错误参数组合并一键复制 CLI / Python 代码。
> - **[12 章可检索中文详细使用手册 (`manual.html`)](https://yangdw2024.github.io/DynaMol/manual.html)**：带左侧悬浮目录、关键词实时过滤与代码块一键复制。
> - **[Google Colab 免费 T4 GPU 云端 Notebook](../notebooks/DynaMol_OPV_Quickstart_Colab.ipynb)**：无需本机显卡，浏览器里 3 分钟跑完 3,512 原子 `PM6:Y6:CHCl3` 全原子蒸发 + 量子迁移率评估。

本说明书专为**第一次下载 DynaMol 的科研用户与研究生**编写。无论你以前是否用过 GROMACS 或命令行，跟着下面 10 分钟走一遍，就能在任意空文件夹独立跑通分子动力学、导出 Origin 作图 CSV 与三维可视化轨迹，并进阶到有机光伏（OPV）原位溶剂蒸发与量子输运计算。

---

## 一、零门槛安装与启动（先避开 90% 新手的第一个坑）

### 1.1 我该选哪种安装方式？

| 你的使用场景 | 最推荐方式 | 一行安装 / 获取命令 |
| :--- | :--- | :--- |
| **Windows / Linux / macOS 解压即用（不想装 Python / Node / Rust）** | [GitHub Releases 便携压缩包](https://github.com/yangdw2024/DynaMol/releases/latest) | Windows 有 N 卡下 `*-windows-x86_64-cuda.zip`（无独显下 `*-cpu.zip`），解压后直接双击 **`DynaMol_QuickStart.bat`** |
| **需要跑 5 行 Python OPV 工作流或对接 PyTorch / ASE 跑 ML/MM** | **PyPI (`pip` / `pipx` / `uv`)** | `pip install -U dynamol`（Ubuntu 24.04 / macOS 系统 Python 请用 `pipx install dynamol` 或 `uv tool install dynamol`） |
| **电脑装了 Node.js，想免环境一键尝鲜** | **npm / `npx`** | `npx @yangdw2024/dynamol doctor` |
| **macOS / Linux 科研工作站包管理器** | **Homebrew / Conda** | `brew install --formula https://github.com/yangdw2024/DynaMol/releases/latest/download/dynamol.rb` |
| **超算集群特殊架构交叉编译或二次开发** | **Cargo 源码编译** | `cargo build --release -p dynamol-cli --features cuda --locked` |

> **重要说明（预编译包已原生内置 CUDA 12 GPU 加速！）**
> - 官方发布的 `-cuda` 预编译包**已经打包好所需的 CUDA 12 运行时动态库**（Windows 自带 `cudart64_*.dll` / `cufft64_*.dll`，Linux 自带 `$ORIGIN/lib`），只要你的电脑装有常规 NVIDIA 显卡驱动，**无需安装几 GB 的 CUDA Toolkit 或 Rust 编译器**即可直接开启 GPU 加速！
> - 使用 `pip install dynamol` 或 `npx @yangdw2024/dynamol` 时，启动器会在首次运行时自动检测本机是否有 NVIDIA GPU：有卡优先拉取 `-cuda` 包（并严格校验 `SHA256SUMS.txt`），无卡或驱动过旧则自动平滑降级到多核 AVX2 `-cpu` 包。
> - **为什么 Windows 直接双击 `dynamol.exe` 窗口会一闪而过？** 因为 `dynamol` 是像 `gmx`、`orca` 一样的**命令行计算引擎**，不是带菜单栏的图形软件。解压便携包后请双击同目录下的 **`DynaMol_QuickStart.bat`**（会自动自检并停留在配置好路径的终端），或在文件夹空白处按住 `Shift` 右键选择 **“在此处打开终端 / PowerShell”**。

### 1.2 空文件夹“黄金三步曲”（不用找任何输入文件！）

打开终端（Windows PowerShell / CMD 或 macOS / Linux Terminal），在**任意空目录**依次输入以下 3 条命令：

```bash
# 第 1 步：体检环境（自动识别 CPU 线程数与 NVIDIA GPU，并运行内置双精度力场自检）
dynamol doctor

# 第 2 步：零文件 5 秒跑通人生第一个 MD + 流式轨迹 CSV 分析！
dynamol demo

# 第 3 步：在当前目录生成一套带中文注释、可直接修改的 GROMACS 标准输入模板
dynamol init my_first_md
```

运行完 `dynamol demo` 后，当前目录下会自动生成 `dynamol_demo_output/` 文件夹，里面包含：
- `demo_traj.xtc`（压缩动力学轨迹）、`final_300k.gro`（末帧三维结构）与 `restart.cpt`（可精确续跑的检查点）；
- `csv/`（共 9 张 CSV 数据表，如 `rdf.csv`、`rho_z.csv`、`time_series.csv`，可直接拖进 **Origin / Excel** 画曲线！）与 `xvg/`（Grace/GROMACS 能量温度曲线）。

> **记住一个万能求助口诀**：任何子命令不知道怎么填参数时，直接加 `--help`（例如 `dynamol --help`、`dynamol run --help`、`dynamol analyze --help`、`dynamol transport --help`、`dynamol remd --help`），都会打印清晰的分类参数说明与可直接复制的示例。

---

## 二、五分钟看懂输入与输出文件（白话速查表）

DynaMol **100% 兼容标准 GROMACS 文本输入**，不需要像 GROMACS 那样先用 `gmx grompp` 编译二进制 `.tpr`，直接喂文本文件就能算：

| 文件后缀 | 角色 | 一句话白话解释 | 是否必填 |
| :--- | :--- | :--- | :---: |
| **`.gro`** | 初始三维坐标 | 记录体系里每个原子的残基名、原子名、`(x, y, z)` 坐标（单位 **nm**，注意 `1 nm = 10 Å`）及末尾一行的模拟盒尺寸。 | **必填** (`--gro`) |
| **`.top` / `.itp`** | 力场拓扑字典 | 记录原子质量、电荷、LJ 参数、键/角/二面角弹簧常数，以及每种分子有多少个。支持 `#include`、`#define` 与 `-I` 力场搜索目录。 | **必填** (`--top`) |
| **`.mdp`** | 模拟参数单 | 标准 GROMACS 参数文件（步数 `nsteps`、步长 `dt`、温度 `ref_t` 等）。在 DynaMol 中**可选**——你可以传 `--mdp md.mdp`，也可以直接用 `--temp 300 --steps 5000` 命令行参数覆盖。 | 可选 (`--mdp`) |
| **`.ndx`** | 原子分组名单 | 标准 GROMACS 索引文件（如 `[ Donor ]`、`[ Acceptor ]`），做 OPV 给受体输运分析或溶质回火时用来指定哪些原子属于给体/受体。 | 按需 (`--ndx`) |
| **`.xtc` / `.dmtj`** | 运动电影轨迹 | `.xtc` 用于原子数固定的常规 MD（VMD / MolNova / PyMOL 均可直读）；**`.dmtj`** 是 DynaMol 专用的动态粒子数轨迹格式，专用于 `--evap-z` 溶剂边跑边挥发（原子数减少）的过程。 | 输出 (`--traj-out`) |
| **`.cpt`** | 断点续跑存档 | 带 CRC/SHA 校验的二进制精确状态（含坐标、速度、盒矢量、控温控压器与随机数状态），断电或分段模拟时用 `--checkpoint-in` 零误差接续。 | 输出/续跑 |

---

## 三、手把手跑通标准流程：模拟 → 断点续跑 → CSV 分析 → 3D 可视化

刚才我们运行了 `dynamol init my_first_md`，它已经在 `my_first_md/` 里放好了 `frame.gro`、`system.top` 和 `md.mdp`。现在我们亲手跑完一套科研标准四连击：

### 3.1 能量最小化 + 正式分子动力学（`--device auto` 自动用 GPU，无卡自动用多核 CPU）

```bash
# （可选但强烈建议新体系先做）陡降法消除初始原子碰撞重叠
dynamol minimize my_first_md/frame.gro my_first_md/system.top \
  --steps 200 --out my_first_md/minimized.gro

# 运行分子动力学（--device auto 会自动优先调用 CUDA GPU，输出目录不存在会自动创建）
dynamol run --device auto \
  --gro my_first_md/minimized.gro \
  --top my_first_md/system.top \
  --mdp my_first_md/md.mdp \
  --steps 500 --stride 25 \
  --traj-out my_first_md/output/prod.xtc \
  --checkpoint-out my_first_md/output/prod.cpt \
  --gro-out my_first_md/output/final.gro \
  --xvg-out my_first_md/output/xvg
```

需要延长模拟时间？一行 `dynamol resume` 无缝续跑：

```bash
dynamol resume \
  --gro my_first_md/minimized.gro \
  --top my_first_md/system.top \
  --checkpoint-in my_first_md/output/prod.cpt \
  --steps 500 --stride 25 \
  --traj-out my_first_md/output/prod_part2.xtc \
  --checkpoint-out my_first_md/output/prod_part2.cpt
```

### 3.2 流式轨迹分析（导出 Origin / Excel 绘图 CSV）与 PDB 可视化转换

```bash
# 跳过前 20% 平衡段（--eq-skip 0.2），统计径向分布函数 RDF 与 Z 向密度剖面
dynamol analyze my_first_md/output/prod.xtc \
  --top my_first_md/system.top \
  --eq-skip 0.2 --z-bins 25 --rdf-rmax 1.0 --rdf-bins 60 \
  --csv-dir my_first_md/output/csv

# 将压缩轨迹导出为多帧 PDB，拖进 MolNova / VMD / PyMOL / OVITO 即可播放 3D 分子动画！
dynamol export my_first_md/output/prod.xtc \
  --out my_first_md/output/vis_frames --format pdb \
  --gro my_first_md/minimized.gro \
  --top my_first_md/system.top
```

### 3.3 内置结构转换与索引分组（零外部依赖替代 `obabel` / `gmx make_ndx`）

```bash
# 1. 结构互转（支持正交与三斜 CRYST1 盒矢量无损转换，兼容 MolNova / VMD / Packmol / ASE）
dynamol convert my_first_md/output/final.gro my_first_md/output/final.pdb
dynamol convert my_first_md/output/final.pdb my_first_md/output/final.xyz

# 2. 自动生成 GROMACS .ndx 分组（System / Heavy / Hydrogens / 各残基 + 自定义合并组）
dynamol make-ndx --gro examples/opv_pm6_y6_fullatom/wet_film.gro \
  --out my_opv.ndx --group Donor=PM6 --group Acceptor=Y6 --group ActiveLayer=PM6,Y6
```

---

## 四、如何准备你自己的分子体系？（3 条成熟路线）

很多人装好引擎后的第二个问题是：**“我想算自己的给体/受体小分子、聚合物或溶液，`.gro` 和 `.top` 怎么来？”** 按你的习惯三选一即可：

1. **路线 A（已有 GROMACS 体系，0 修改直接算）**：
   如果你手头已有 GROMACS 的 `.gro` + `.top`（哪怕里面用了 `#include "oplsaa.ff/forcefield.itp"` 或多个子 `.itp`），直接运行：
   ```bash
   dynamol run --device auto --gro conf.gro --top topol.top --mdp prod.mdp -I /path/to/itp_folder --traj-out traj.xtc
   ```
2. **路线 B（从化学结构式 / Gaussian / ORCA 波函数从头搭建有机光电分子）**：
   - 用 `Gaussian` / `ORCA` / [**CalChem**](https://github.com/yangdw2024/CalChem) 优化单分子几何结构；
   - 用 [**WaveCraft**](https://github.com/yangdw2024/WaveCraft)（Multiwfn 图形工作台）一键计算 `RESP` / `RESP2` 或 `AM1-BCC` 原子电荷；
   - 用 `Sobtop`、`ACPYPE` 或 `LigParGen` 生成分子的 `.itp` 与单分子 `.gro`；
   - 用 `Packmol` 或 `gmx insert-molecules` 将给体、受体和溶剂（如氯仿 `CHCl3`）装入模拟盒（若要做薄膜蒸发，记得在 Z 轴上方留出 3–5 nm 的真空顶空层！）。
3. **路线 C（使用同生态图形化工作台一键打包）**：
   在 [**MolForge**](https://github.com/yangdw2024/MolForge) 或 [**GROMACS-Studio**](https://github.com/yangdw2024/GROMACS-Studio) 中可视化搭好体系并导出标准运行包（`dynamol.run_bundle.v1`），然后一行命令完成校验、动力学、形貌分析与输运评估：
   ```bash
   dynamol inspect-bundle ./my_opv_bundle
   dynamol run-bundle ./my_opv_bundle --device auto --fast --analyze --transport
   ```

---

## 五、核心杀手锏 1：OPV 共混薄膜原位溶剂挥发与二维退火

传统 MD 软件模拟旋涂成膜时，必须“跑一段 → 停机写脚本删气相溶剂 → 手工改 `.top` 分子数 → 重新编译运行”，一旦拓扑里有两段同名溶剂就会发生原子错位爆炸。DynaMol 在引擎底层原生支持**不停机整分子吸收区动态挥发**。

### 5.1 薄膜蒸发物理图像与四个黄金参数规则

在模拟盒中，Z 轴从 `0` 到 `Lz` 依次为：**底部衬底反射墙（`z = 0`）→ 湿膜共混液相区 → 气相蒸发吸收线（`z = evap_z`）→ 顶部反射墙（`z = Lz`）**。配置参数时只需记住 4 条铁律（也可在 **[在线沙盒 `demo.html`](https://yangdw2024.github.io/DynaMol/demo.html)** 中可视化调节）：
1. **必须同时开 `--z-walls --3dc`**：上下 9-3 软墙防止分子穿过周期边界跑到衬底背面；Yeh–Berkowitz `3dc` 消除二维平板伪偶极相互作用（此时盒长 $L_z$ 建议不小于湿膜厚度的 2–3 倍，且 `cx = cy = 0`）。
2. **`0 < evap_z < Lz`**：质心飞过 `evap_z` 高度且匹配 `--evap-template CF`（溶剂残基/分子类型名）的整颗溶剂分子会被事务级移除，剩余原子电荷自动精确守恒。
3. **动态轨迹后缀用 `.dmtj`，同时保存 `--gro-out` 与 `--top-out`**：因为过程中原子总数在减少，轨迹请存为 `evap.dmtj`，并在结束时输出删完溶剂后的干膜 `dried.gro` 与 `dried.top` 供后续退火和输运使用！
4. **后续干膜退火控压用 `--anisotropic-xy` 或 `--semiisotropic`（切勿使用默认 3D 各向同性控压！）**：顶部有真空层时，若允许 Z 轴参与气压缩放（如默认 3D 各向同性或 `--anisotropic`），1 bar 外压会把真空层瞬间压塌；DynaMol 中的 `--semiisotropic`（XY 等比缩放）与 `--anisotropic-xy`（XY + 面内剪切弛豫）均严格锁定 $L_z$ 恒定。

### 5.2 三种运行方式（拿仓库自带的 3,512 原子全原子 `PM6:Y6:CHCl3` 套件直接实操）

*(若你在仓库外独立目录工作，可先克隆仓库或解压 Release 包，执行 `dynamol init my_opv --kit opv-fullatom` 将整套 3,512 原子全原子套件复制到你的工作目录！)*

#### 姿势 A：5 行 Python 面向对象 SDK（最省心，自动串起 EM → 挥发 → 2D 退火 → 量子迁移率）

将以下 5 行保存为 `run_opv.py` 并执行 `python run_opv.py`：

```python
from dynamol import Simulation, EvaporationProtocol, OPVTransportPipeline

sim = Simulation("examples/opv_pm6_y6_fullatom/wet_film.gro", "examples/opv_pm6_y6_fullatom/system.top", work_dir="opv_out", device="auto", fast=True)
stages = sim.evaporate(EvaporationProtocol(evap_z_nm=5.6, evap_template="CF", evap_steps=1500, anneal_steps=600))
report = OPVTransportPipeline(stages["evap"].top_out, ndx="examples/opv_pm6_y6_fullatom/index.ndx", donor_group="Donor", acceptor_group="Acceptor").run(stages["anneal"].traj_out)
print(report.summary())
```

#### 姿势 B：零代码声明式 JSON 工作流（支持 `--resume` 断点跳过已完成阶段）

```bash
dynamol workflow examples/workflow_binary_opv.json --resume
```

#### 姿势 C：科研生产级 4 fs HMR 高速蒸发 CLI 模板

```bash
dynamol run --device auto --fast \
  --gro examples/opv_pm6_y6_fullatom/wet_film.gro \
  --top examples/opv_pm6_y6_fullatom/system.top \
  --cutoff 1.1 --lj-modifier shift --dispcorr enerpres \
  --spme-grid 36,20,36 --ewald-rtol 1e-5 --3dc --ewald-zfac 3.0 \
  --z-walls --wall-density 8.0 --wall-r-linpot 0.15 --wall-type c3 \
  --lincs --hmr 3.0 --dt 0.004 --constraints h-bonds \
  --temp 330 \
  --evap-z 5.6 --evap-template CF --evap-every 25 \
  --steps 250000 --stride 1000 \
  --traj-out opv_out/evap.dmtj \
  --gro-out opv_out/dried_film.gro \
  --top-out opv_out/dried_film.top
```

---

## 六、核心杀手锏 2：OPV 相分离形貌、KPM-TLT 量子迁移率与双极性 ToF 器件物理

干膜退火轨迹跑完后，一行 `dynamol transport` 即可完成从分子形貌到器件迁移率与内量子效率（IQE）的全套表征：

```bash
dynamol transport opv_out/annealed.xtc \
  --top opv_out/dried_film.top \
  --ndx examples/opv_pm6_y6_fullatom/index.ndx \
  --donor-group Donor --acceptor-group Acceptor \
  --coupling-model fmo-sk \
  --kmc-mode all --polarizable --dynamic-coulomb \
  --dynamic-disorder --vib-spectrum \
  --csv-dir opv_out/device_csv
```

*(若你已用 `CalChem` / `ORCA` 算好了 DFT 第一性原理二聚体转移积分表，加上 `--qc-couplings qc_dimers.json` 即可无缝覆盖内置的 `FmoSlaterKoster` 耦合值。)*

**输出的 CSV 文件怎么看、怎么画论文图？**
- `opv_device_report.csv`：汇总表，包含 3D 体素相纯度（Domain Purity）、给受体界面比表面积 `S/V` ($\text{nm}^{-1}$)、Z 向 $\pi$-$\pi$ 贯通率、Thole 极化能量无序度 $\sigma_E$ (eV)、空穴/电子 `KPM-TLT` 迁移率 $\mu_h, \mu_e$ ($\text{cm}^2\text{V}^{-1}\text{s}^{-1}$)、迁移率平衡比 $\mu_h/\mu_e$、激子扩散长度 $L_D$ (nm) 与 Onsager–Braun 场致解离 IQE。
- `tlt_temperature_dependence.csv`：不同温度 $T$ 下的瞬态局域化长度 $L_\tau(T)$ 与迁移率 $\mu_{\text{TLT}}(T)$（区分带状瞬态局域化与热激活跳跃机制）。
- `peierls_conductivity.csv`：KPM 切比雪夫展开的实部光学电导率谱 $\sigma_1(\hbar\omega)$（展示高频分子内量子振动重整化与局域化峰）。
- `bipolar_tof.csv`：含阴阳极镜像电荷与 2D 周期 Parry/Ewald 静电场的双极性渡越时间（ToF）瞬态光电流衰减曲线 $I(t)$。

---

## 七、进阶工作流：副本交换自由能（`REMD` / `REST2` / `HREX` / `REUS` → `MBAR` / `WHAM`）

### 7.1 温度副本交换（`T-REMD`）与溶质回火（`REST2`）

```bash
dynamol remd --mode rest2 --device auto --fast \
  --gro solvated.gro --top system.top \
  --solute-group MOLA \
  --temps 300,340,385,440 \
  --steps 25000 --exchange-every 50 \
  --demux-out remd_demux --checkpoint-out rest2.remd.cpt
```

### 7.2 炼金术软核哈密顿量副本交换（`HREX`）直连 `MBAR`

```bash
# 1. 并发采样全部 lambda 窗口并写出交叉能量矩阵 u_nk.json
dynamol remd --mode hrex --device auto --fast \
  --gro solvated.gro --top system.top \
  --alchemical-atoms 1-4 \
  --lambdas 0.0,0.2,0.4,0.6,0.8,1.0 \
  --steps 10000 --exchange-every 50 \
  --unk-out hrex_unk.json

# 2. 一键求解 MBAR / BAR / TI 自由能差与相邻窗口态重叠矩阵 O_ij
dynamol mbar --inputs hrex_unk.json --method mbar --temp 300
```

### 7.3 副本交换伞形采样（`REUS`）直连 `WHAM` 平均力势（PMF）

```bash
dynamol remd --mode reus --device auto --fast \
  --gro slab.gro --top system.top \
  --umbrella-centers 1.2,1.5,1.8,2.1,2.4,2.7 --umbrella-k 1000.0 \
  --steps 10000 --exchange-every 50 --out-dir reus_windows

dynamol wham --inputs reus_windows/windows.json --bins 60 --boot 50 --out pmf.csv
```

### 7.4 高阶 Python SDK：`ReplicaExchangeWorkflow` 一行编排 REMD + MBAR

```python
from dynamol import ReplicaExchangeWorkflow

wf = ReplicaExchangeWorkflow(
    gro="solvated.gro", top="system.top", mode="hrex",
    lambdas=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    alchemical_resname="CH4", steps=3000, device="auto",
)
fe = wf.run(run_mbar=True)
print(f"ΔG = {fe.total_dg_kj_mol:.2f} ± {fe.total_dg_err_kj_mol:.2f} kJ/mol (accept={fe.mean_acceptance_rate:.2%})")
```

---

## 八、进阶工作流：双向 PME 极化混合 `ML/MM`（ONNX C-ABI 或 PyTorch / ASE）

### 方式 A：零 Python 进程开销的原生 ONNX Runtime C-ABI（最快，实测提速 `1.50×`）

配置好 `ORT_DYLIB_PATH`（指向本机 `onnxruntime.dll` / `libonnxruntime.so` / `libonnxruntime.dylib`）后直接运行：

```bash
dynamol run --device auto --fast \
  --gro solvated.gro --top system.top \
  --external-force-onnx mlip_config.json \
  --external-force-pme --mlmm-zero-subset-charges \
  --steps 10000 --dt 0.001 --temp 300
```

### 方式 B：Python SDK 桥接 PyTorch / MACE / ONIOM / ASE

```python
from dynamol import (
    DynaMolEngine,
    MLMMForceServer,
    PmeElectrostaticWrapper,
    TopologyElementMapper,
    TorchMLIPAdapter,
)

mapper = TopologyElementMapper.from_files("examples/quickstart/frame.gro", "examples/quickstart/system.top")
adapter = PmeElectrostaticWrapper(
    TorchMLIPAdapter("solute_mlip.pt", mapper=mapper, subset_indices=[0, 1, 2, 3], embedding="electrostatic")
)

with MLMMForceServer(adapter, subset_indices=[0, 1, 2, 3], env_cutoff_nm=1.0, use_pme=True) as server:
    eng = DynaMolEngine()
    res = eng.run(
        gro="examples/quickstart/frame.gro",
        top="examples/quickstart/system.top",
        steps=100,
        dt=0.001,
        device="auto",
        external_force_shm=server.shm_spec,
        mlmm_zero_subset_charges=True,
    )
    print("Final step potential (kJ/mol):", res["trajectory"][-1]["potential_kj"])
```

---

## 九、新手高频踩坑与 10 秒排错表

| 现象 / 报错信息 | 真正原因 | 10 秒解决方法 |
| :--- | :--- | :--- |
| Windows 双击 `dynamol.exe` 黑框一闪就没了 | `dynamol` 是命令行程序，不带参数双击打印完提示即退出 | 双击压缩包里的 **`DynaMol_QuickStart.bat`**，或在文件夹打开 PowerShell 输入 `.\dynamol.exe doctor` |
| 用 `pip` / `npx` 装好后找不到 `examples/` 文件夹 | `pip` / `npx` 只把可执行程序装进系统路径，你的当前目录是空的 | 直接运行 `dynamol demo`（免文件演示）或 `dynamol init my_md`（把示例模板释放到当前目录） |
| 刚开始跑几步就提示 `NaN` / `LINCS` 不收敛 / 能量极大 | 初始装盒结构存在原子重叠碰撞，或时间步长 `dt` 过大 | 先运行 `dynamol minimize in.gro system.top --steps 500 --out em.gro` 消除碰撞；未开 `--hmr 3.0 --lincs` 时步长用 `--dt 0.001`（1 fs） |
| 做薄膜模拟开了控压后真空层被瞬间压没了（$L_z$ 变小） | 真空层压强为 0，默认 3D 各向同性控压会把 Z 轴压扁 | 二维平板/有真空顶空体系退火时，务必加上 **`--anisotropic-xy`** 或 **`--semiisotropic`**（只弛豫 XY 面积，严格锁定 $L_z$ 不变） |
| 提示 `cannot open ...itp` 找不到子拓扑文件 | `.top` 里的 `#include` 文件在别的目录 | 加上 `-I <你的itp所在目录>`（可重复多次传多个目录）或设置环境变量 `GMXLIB` |
| Linux / macOS 执行 `pip install` 报 `externally-managed-environment` | 触发系统 Python PEP 668 保护 | 改用 `pipx install dynamol`、`uv tool install dynamol` 或 `npx @yangdw2024/dynamol` |
| macOS 首次运行提示“无法验证开发者” | macOS 下载文件隔离标记（Gatekeeper） | 在终端运行一次 `xattr -d com.apple.quarantine ./dynamol` 即可 |
| 开启 `--external-force-pme` 报经典点电荷警告 | ML 区域若保留力场点电荷会与 PME 极化场重复计算静电 | 加上 `--mlmm-zero-subset-charges` 自动清零 ML 子集经典电荷并修正自能 |
