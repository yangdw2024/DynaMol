# M1 CUDA 隔离原型

工作树位于 `E:/YDW/DynaMol/.cache/worktrees/m1`，分支 `prototype/m1`。原型实现 f64 LJ 单点计算、正交与三斜周期盒、三种既有截断、能量、逐原子力和九分量对维里。运行时与设备异常均返回错误；重叠与 0.04 nm 近距对有明确原子索引。CPU 与 Oracle 的物理算法保持独立。

| `point` 后端 | 实际路径 |
|---|---|
| `cuda-f64` | 全对扫描的双精度诊断，最多 4096 原子 |
| `cuda-tiled-f64` | 4×4 空间分簇，GPU 双精度求能量、力和维里 |
| `cuda-tiled-mixed` | 同一分簇和 f64 几何截断，FP32 短程力，排斥区补偿，2³² 定点合力 |

分簇表由主机按空间格建立。GPU 以固定顺序计算每个原子的合力，输出按输入编号排列。混合精度核检查单对力和有符号合力累加，失败时返回错误及原子索引。当前入口执行静态单点和主机与设备往返。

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

`verify_cuda.py` 对 S0/S1/S2/S3、三种截断逐项比较 CPU、Oracle 和独立 65 位解析力，Force-switch 增加高精度仿射盒微扰维里核查。每个单点独立运行三次检查文本输出字节，另核查两个错误场景的非零退出码和索引。三次单点复现的结果仅覆盖静态输出；5000 步动力学确定性门禁尚未运行。

跨引擎入口为 `verification/compare_gromacs.py --gmx <GROMACS 2026程序> --backend cuda-tiled-f64`。`verification/verify_tiled.py --gmx <GROMACS 2026双精度程序>` 生成固定种子的 1 万和 10 万粒子开发构型，记录 CPU、双精度及混合精度 GPU 和真实 GROMACS 的能量、力、维里和原始输入。本机用 WSL GROMACS 2026.3 double 与 Windows CUDA 互操作。运行配置及结果见 [M1 分簇实测](2026-11-26_M1分簇与混合精度.md)。

## 后续工作

M0 的原始 G1、FL-002 和 FL-003 仍阻塞正式验收。下一步把分簇表接入驻留 Velocity Verlet，并在达到半个邻居缓冲宽度时重建列表。随后做三次 5000 步复现、软核最小化、平衡态大体系的百万步 NVE 与 RDF，并实测三种分簇尺寸及显存和吞吐。
