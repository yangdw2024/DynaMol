# M1 CUDA 隔离原型

工作树位于 `E:/YDW/DynaMol/.cache/worktrees/m1`，分支 `prototype/m1`。原型实现 f64 LJ 单点计算、正交与三斜周期盒、三种既有截断、能量、逐原子力和九分量对维里。运行时与设备异常均返回错误；重叠与 0.04 nm 近距对有明确原子索引。CPU 与 Oracle 的物理算法保持独立。

| `point` 后端 | 实际路径 |
|---|---|
| `cuda-f64` | 全对扫描的双精度诊断，最多 4096 原子 |
| `cuda-tiled-f64` | 4×4 空间分簇，GPU 双精度求能量、力和维里 |
| `cuda-tiled-mixed` | 同一分簇和 f64 几何截断，FP32 短程力，排斥区补偿，2³² 定点合力 |
| `cuda-softcore` | 接收额外的 `alpha lambda` 参数，计算同一分簇上的双精度软核 LJ |

分簇表由主机按空间格建立。GPU 以固定顺序计算每个原子的合力，输出按输入编号排列。混合精度核检查单对力和有符号合力累加，失败时返回错误及原子索引。固定盒 NVE 的坐标、速度、质量和合力由 GPU 保持，邻居表重建时按位移回传坐标。

## 构建与核查

在该工作树中运行，使用已安装在 D 盘的 Windows Rust/MSVC/CUDA 工具链。当前编译架构为本机 RTX 5060 Ti 的 sm_120，关闭 FMA 收缩。

```powershell
. ./scripts/enter-build.ps1
cargo build --release -p dynamol-cli --features cuda --locked --offline
& "$env:CARGO_TARGET_DIR/release/dynamol.exe" point cuda-tiled-mixed examples/dimer.lj
cargo test --release --workspace --all-features --locked --offline -- --nocapture
cargo clippy --release --workspace --all-targets --all-features --locked --offline -- -D warnings
python -B verification/verify_cuda.py --backend cuda-tiled-f64
```

`verify_cuda.py` 对 S0/S1/S2/S3、三种截断逐项比较 CPU、Oracle 和独立 65 位解析力，Force-switch 增加高精度仿射盒微扰维里核查。每个单点独立运行三次检查文本输出字节，另核查两个错误场景的非零退出码和索引。

跨引擎入口为 `verification/compare_gromacs.py --gmx <GROMACS 2026程序> --backend cuda-tiled-f64`。`verification/verify_tiled.py --gmx <GROMACS 2026双精度程序>` 生成固定种子的 1 万和 10 万粒子开发构型，记录 CPU、双精度及混合精度 GPU 和真实 GROMACS 的能量、力、维里和原始输入。本机用 WSL GROMACS 2026.3 double 与 Windows CUDA 互操作。运行配置及结果见 [M1 分簇实测](2026-11-26_M1分簇与混合精度.md)。

`dynamol nve --deterministic` 选择混合精度驻留积分，`--cuda-f64` 选择双精度 GPU 路径。后续参数沿用 CPU NVE 的几何、质量速度文件、步长、步数和新输出目录。可在输入路径前加 `--frames-every N` 调整坐标采样频率。复现程序 `verification/verify_cuda_nve.py` 检查短轨迹、跨周期面、重建及 5000 步末态。详情见 [驻留积分记录](2026-11-27_M1驻留积分.md)。

`dynamol nve --fast` 默认使用 8×8 分簇，`--clusters 4x4|8x4|8x8` 可切换规格。`--rebuild-every N` 可在位移保护之外强制周期建表，`--thermo-every N` 可调整热力学取样。三种规格的短程验证与 10 万粒子同卡对照见 [M1 同卡性能实测](2026-11-27_M1同卡性能.md)。

`dynamol minimize --softcore <input.lj> <max-attempts> <new-output-dir> [alpha lambda]` 运行限位移的最速下降，成功时写出可直接交给标准 NVE 的 `minimized.lj`。在固定 1 万粒子 0.04 nm 近距用例中，16 次尝试后最大标准力约为 865.63 kJ/(mol·nm)，所得构型续跑 2 ps。解析对照、GROMACS 实测与命令见 [软核最小化记录](2026-11-27_M1软核最小化.md)。

`verification/prepare_s5.py` 用 GROMACS 2026 双精度制备 10 万粒子液态初态。`verification/verify_s5.py` 以同一初态运行 CUDA 和 GROMACS，核查单点、全步能量漂移及 191 点 RDF。已完成 2,000 步实测，生产参数和实时状态见 [长程基准记录](2026-11-27_M1长程基准.md)。

## 后续工作

M0 的原始 G1、FL-002 和 FL-003 仍阻塞正式验收。百万步 NVE 和 RDF 以长程运行报告为准。M1-G4 已取得三种分簇的同卡速度、显存采样及 Nsight Compute 日志，吞吐仍低于验收门槛。
