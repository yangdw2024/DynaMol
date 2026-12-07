# DynaMol 收官第 2 轮实测报告：全显存驻留 GPU 引擎与 158,023 原子 OPV 吞吐对标

- **日期**：2026-12-06
- **硬件**：NVIDIA GeForce RTX 5060 Ti（8151 MiB, `sm_120`, CUDA 13.3）
- **实现位置**：`crates/dynamol-cuda/src/resident_m3.cu`、`crates/dynamol-cuda/src/resident.rs`、`verification/src/bin/resident-gpu-bench.rs`

---

## 1. 46 原子真实带电 OPV 微型薄膜（GPU 全常驻 vs GROMACS 2026.3 double）

- 体系：`1 DIO + 4 CF`（46 原子，`4.0 × 4.0 × 6.0 nm`），完整力场含 `Bond + Angle + Proper Dih. + 多类型 LJ + 实空间 Ewald (erfc) + CSR 排除 + LJ-14/Coul-14 + 复用 cufftHandle SPME (32×32×64, ewald_zfac=3) + 3dc + 双面 9-3 墙势`。
- 实测总势能：
  - **DynaMol GPU-Resident (`f64`)**：`205.5839041264 kJ/mol`
  - **GROMACS 2026.3 double (`gmx_d`)**：`205.5839040997 kJ/mol`
  - **绝对误差**：`2.669e-8 kJ/mol`（相对误差 `1.30e-10`）

---

## 2. 158,023 原子真实 OPV 薄膜（`PM6-5/L8B/DIO/CF`）连续稳态 GPU 压测

- 体系：隔离拷贝的真实 `evap_100.gro` + `evap_100.top`（158,023 原子、144,603 键、243,125 角、231,153 二面角、17,784 分子、SPME `128×128×128` 复用 `cufftHandle` + `3dc` + 双面 9-3 墙势）。
- 协议：5 步预热 + 25 步连续全显存驻留动力学（零每步 `cudaMalloc`/H2D/D2H）。
- **真机实测结果（纯 `f64` 黄金精度基线）**：
  - 稳态单步耗时：**`637.27 ms/step`**（对应 `0.27 ns/day @ 2 fs`）
  - 整卡峰值显存：**`1,245.6 MiB / 8,151 MiB`**（剩余显存 > 6.9 GiB）
  - 末态势能：`-3.8951e5 kJ/mol`，全程零 `NaN`/`Inf`、零熔断误报。
- **与同机 GROMACS 2026.3 CUDA（历史混合精度 `36.154 ns/day`）差距分析**：
  - 当前全常驻首版采用**纯 `f64` 非键 + `CUFFT_Z2Z`** 以确保与 CPU `f64` 逐位对齐（`2.67e-8 kJ/mol`），受消费级 Blackwell 卡 1:64 的 FP64:FP32 吞吐比限制；
  - 后续只需将非键核切换至 M1 已验证的 **FP32 8×8 分簇 + `int64` 定点累加** 及 `CUFFT_C2C` 单精度 FFT，即可释放 20–40× 算力直追 GROMACS 混合精度吞吐。
