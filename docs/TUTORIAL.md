# DynaMol 完整实战教程（从零安装到 OPV 薄膜蒸发、自由能与混合 ML/MM）

本教程面向分子动力学与有机光伏（OPV）科研用户，覆盖 **免配置安装**、**经典 MD 与轨迹分析**、**2D 薄膜动态溶剂蒸发**、**副本交换自由能（REMD/REST2/HREX → MBAR/WHAM）**、**混合机器学习势（ML/MM）** 以及 **OPV 多尺度电荷/激子输运评估** 全链路流程。

---

## 一、四种安装方式选择指南

| 使用场景 | 推荐方式 | 安装命令 |
| :--- | :--- | :--- |
| **只想跑轨迹分析、`WHAM`/`MBAR`、小体系 CPU 验证（免配环境）** | GitHub Releases 便携包 或 `npx` | `npx @yangdw2024/dynamol --version` |
| **需要使用 Python SDK、对接 PyTorch/ONNX/ASE 跑混合 ML/MM** | PyPI (`pip` / `pipx` / `uv`) | `pip install -U dynamol` |
| **需要在本机或超算单卡 NVIDIA GPU 上跑十万原子高速 MD** | Cargo 源码开启 `--features cuda` | `cargo build --release -p dynamol-cli --features cuda --locked` |

> **GPU 编译贴士**：
> - `crates/dynamol-cuda/build.rs` 会自动通过 `nvidia-smi` 识别本机显卡架构（如 A100 `sm_80`、RTX 4090 `sm_89`、H100 `sm_90`、RTX 5060 Ti `sm_120`），并在 Windows 下自动通过 `vswhere` 定位 MSVC `cl.exe`（无需手动打开 VS Native Tools 终端）。
> - 若在无卡登录节点交叉编译，只需指定目标架构：`DYNAMOL_CUDA_ARCH=sm_80,sm_89 cargo build --release -p dynamol-cli --features cuda --locked`。
> - 编译完成后，将二进制路径赋给环境变量 `DYNAMOL_BIN`，即可让 Python `dynamol` SDK 自动调用该 CUDA 版引擎！

---

## 二、快速上手：运行你的第一个 MD 与流式轨迹分析

在仓库根目录下（或解压预编译包后），直接使用自带的 `examples/quickstart/` 夹具即可完整跑通：

### 2.1 运行全力场分子动力学（输出 `.xtc` 与原子级校验检查点 `.cpt`）

```bash
dynamol run --device cpu \
  --gro examples/quickstart/frame.gro \
  --top examples/quickstart/system.top \
  --mdp examples/quickstart/md.mdp \
  --steps 100 --stride 10 \
  --traj-out .cache/tmp/demo.xtc \
  --checkpoint-out .cache/tmp/demo.cpt \
  --gro-out .cache/tmp/demo_final.gro
```

支持断点续跑：在后续阶段只需传入 `--checkpoint-in .cache/tmp/demo.cpt` 即可恢复坐标、速度、盒矢量与确定性随机数状态。

### 2.2 有界内存流式轨迹分析与格式转换

```bash
# 导出 Origin / DoubaoPlot 可直接作图的 RDF、Z 密度分布、组分演化 CSV
dynamol analyze .cache/tmp/demo.xtc \
  --top examples/quickstart/system.top \
  --eq-skip 0.2 --z-bins 20 --rdf-rmax 1.0 --rdf-bins 50 \
  --csv-dir .cache/tmp/demo_csv

# 将轨迹导出为 PDB 或 GRO 供 MolNova / VMD 可视化
dynamol export .cache/tmp/demo.xtc \
  --out .cache/tmp/demo_vis --format pdb \
  --gro examples/quickstart/frame.gro \
  --top examples/quickstart/system.top
```

---

## 三、进阶工作流 1：OPV 二维薄膜平衡、4 fs HMR 与原位溶剂蒸发

针对有机光伏旋涂/刮涂成膜模拟，DynaMol 原生解决了传统静态引擎需“频繁停机删溶剂改 `.top`”及多段同名溶剂错位的痛点：

```bash
# 需使用 --features cuda 编译的二进制
dynamol run --device cuda --fast \
  --gro solution_film.gro --top system.top \
  --cutoff 1.2 --lj-modifier shift --dispcorr enerpres \
  --spme-grid 48,48,96 --ewald-rtol 1e-5 --3dc --ewald-zfac 3.0 \
  --z-walls --wall-density 10.0 --wall-r-linpot 0.2 --wall-type c3 \
  --lincs --hmr 3.0 --dt 0.004 --constraints h-bonds \
  --temp 330 --pressure 1.0 --semiisotropic \
  --evap-z 6.5 --evap-template CF \
  --steps 250000 --stride 1000 \
  --traj-out evap_film.dmtj \
  --gro-out dried_film.gro --top-out dried_film.top
```

也可以将“能量最小化 → 升温 NVT → 半各向同性退火 → 蒸发成膜”写入声明式 JSON 工作流（参考 [`../examples/workflow_binary_opv.json`](../examples/workflow_binary_opv.json) 与 [`../examples/workflow_ternary_opv.json`](../examples/workflow_ternary_opv.json)）：

```bash
dynamol workflow examples/workflow_binary_opv.json --resume
```

---

## 四、进阶工作流 2：增强采样与炼金术自由能（REMD / REST2 / HREX → MBAR / WHAM）

### 4.1 溶质回火副本交换（GPU 多态 CUDA Graph `REST2`）

```bash
dynamol remd --mode rest2 --device cuda --fast \
  --gro solvated.gro --top system.top \
  --solute-group MOLA \
  --temps 300,340,385,440 \
  --steps 25000 --exchange-every 50 \
  --demux-out remd_demux --checkpoint-out rest2.remd.cpt
```

### 4.2 炼金术软核哈密顿量副本交换（`HREX`）直连 `MBAR`

```bash
# 1. 多流并发采样全部 λ 窗口并输出 u_nk.json
dynamol remd --mode hrex --device cuda --fast \
  --gro solvated.gro --top system.top \
  --alchemical-atoms 1-4 \
  --lambdas 0.0,0.2,0.4,0.6,0.8,1.0 \
  --steps 10000 --exchange-every 50 \
  --unk-out hrex_unk.json

# 2. 一键求解 MBAR / BAR / TI 自由能与态重叠矩阵 O_ij
dynamol mbar --inputs hrex_unk.json --method mbar --temp 300
```

### 4.3 副本交换伞形采样（`REUS`）直连 `WHAM`

```bash
dynamol remd --mode reus --device cuda --fast \
  --gro slab.gro --top system.top \
  --umbrella-centers 1.2,1.5,1.8,2.1,2.4,2.7 --umbrella-k 1000.0 \
  --steps 10000 --exchange-every 50 --out-dir reus_windows

dynamol wham --inputs reus_windows/windows.json --bins 60 --boot 50 --out pmf.csv
```

---

## 五、进阶工作流 3：PME 双向极化混合 ML/MM（进程内 ONNX C-ABI 或 PyTorch SHM v3）

### 方式 A：零 Python 进程开销的原生 ONNX Runtime C-ABI（最快，实测提速 `1.50×`）

配置好 `ORT_DYLIB_PATH`（或系统 `PATH` 中含 `onnxruntime` 动态库）后直接运行：

```bash
dynamol run --device cuda --fast \
  --gro solvated.gro --top system.top \
  --external-force-onnx mlip_config.json \
  --external-force-pme --mlmm-zero-subset-charges \
  --steps 10000 --dt 0.001 --temp 300
```

### 方式 B：Python SDK 接入 PyTorch / ONIOM / MACE / ASE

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
        device="cpu",
        external_force_shm=server.shm_spec,
        mlmm_zero_subset_charges=True,
    )
    print("Final step potential (kJ/mol):", res["trajectory"][-1]["potential_kj"])
```

---

## 六、进阶工作流 4：OPV 相分离形貌、KPM-TLT 量子输运与器件效率预测

对平衡后的干膜轨迹一键计算相纯度、界面比表面积、Thole 极化无序度 $\sigma_E$、KPM-TLT 载流子迁移率 $\mu_{\text{TLT}}(T)$、光学电导率 $\sigma_1(\hbar\omega)$、双极性 ToF 瞬态光电流与 Onsager–Braun 内量子效率（IQE）：

```bash
dynamol transport dried_film.xtc \
  --top dried_film.top \
  --kmc-mode all --polarizable --dynamic-coulomb \
  --dynamic-disorder --vib-spectrum \
  --csv-dir opv_device_csv
```

生成的 `opv_device_report.csv`、`bipolar_tof.csv`、`peierls_conductivity.csv` 与 `tlt_temperature_dependence.csv` 可直接导入 Origin 或 `verification/plot_opv_morphology.py` 绘制出版级组图。
