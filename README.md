# DynaMol

M0 的单组分 Lennard–Jones CPU 原型，支持单点计算和固定盒 NVE 动力学。输入静态坐标后，用 Rust CPU 邻居表或独立的双循环 Oracle 计算势能、逐原子力和三乘三对维里。构建、示例与测试均可离线运行。

## 跑第一个算例

在 Windows PowerShell 进入 E:\YDW\DynaMol。当前本机使用 D 盘的 Rust、MSVC 和 CUDA 工具链。

```powershell
. ./scripts/enter-build.ps1
cargo build --release --workspace --locked --offline
cargo run --release --locked --offline -p dynamol-cli -- point cpu examples/dimer.lj
cargo run --release --locked --offline -p dynamol-cli -- point oracle examples/dimer.lj
```

输入依次为六个盒参数 `ax by cz bx cx cy`、三个 LJ 参数 `sigma epsilon cutoff`、截断模式和每个粒子的笛卡尔坐标。行末可以加 `#` 注释。截断模式支持 `plain`、`shift` 或 `switch 0.8`（数字为切换起始半径）。长度单位为 nm，能量与维里为 kJ/mol，力为 kJ/(mol·nm)。输出的原子和维里行索引从零开始。

## 检验

```powershell
. ./scripts/enter-build.ps1
cargo test --workspace --release --locked --offline -- --nocapture
./verification/cuda-smoke/run.ps1
cargo build --workspace --release --locked --offline
python -B verification/verify_l1.py
python -B verification/diagnose_s2.py
python -B verification/check_lj_reference.py
```

L1 脚本分别调用两个后端，对指定的全部粒子和六个独立应变分量做检验。它同时报告生产核总能量的直接中心差分、独立 50 位十进制势能差分及牛顿第三定律。退出码 1 表示至少一项超过冻结门槛。S2 诊断中另列的减半步长仅用于定位误差。

最新修正将 Oracle 的基础 LJ 力改为距离平方表达式。新增的 65 位解析回归覆盖三种截断及坐标扰动。当前固定 S2 两后端最大力差为 4.66e-15 kJ/(mol·nm)，G1 的中心差分仍有超限。实测及候选验收方法见 [G1 修复与待批方案](docs/2026-11-25_G1修复/实测与待批方案.md)。

`verification/compare_gromacs.py --gmx <可执行程序>` 在隔离目录生成六套独立输入，运行 grompp、零步 mdrun、energy 和 traj，并与 DynaMol 同帧比较。WSL 复现方式和本轮证据见 [实测记录](docs/2026-11-25_M0/实测记录.md)。一次 CUDA 矢量加法只检验工具链与设备往返。实际薄膜和 GPU 力场尚在后续里程碑。

## 运行 NVE

几何文件沿用单点输入。速度文件每行依次为质量（u）及三个笛卡尔速度分量（nm/ps），行顺序与几何文件相同。复现 512 粒子算例时使用同一份已热化的初始坐标和速度。

```powershell
. ./scripts/enter-build.ps1
cargo build --workspace --release --locked --offline
$initial = ".cache/runs/g3-equil-01"
& "$env:CARGO_TARGET_DIR/release/dynamol.exe" nve "$initial/initial.lj" "$initial/initial.vel" 0.001 1000 ".cache/runs/nve-example"
python -B verification/verify_nve.py $initial
```

输出目录须为新路径。thermo.tsv 记录第 0 步及后续每步的势能、动能、总能与三维总动量；frames.tsv 给出采样步的主盒坐标、镜像计数和全步速度。complete.txt 标记已写完的运行。初态及制备证据见[本轮实测与复核](docs/2026-11-25_M0续研/实测与复核.md)。
