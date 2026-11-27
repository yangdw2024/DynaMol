# M1 CUDA 隔离原型

工作树位于 `E:/YDW/DynaMol/.cache/worktrees/m1`，分支 `prototype/m1`。原型实现 f64 LJ 单点计算、正交与三斜周期盒、三种既有截断、能量、逐原子力和九分量对维里。运行时与设备异常均返回错误；重叠与 0.04 nm 近距对有明确原子索引。CPU 与 Oracle 的物理算法保持独立。

当前核是逐原子直接求和，最多接受 4096 原子。每次调用执行主机与设备数据往返，尚未加入分簇、f32/int64 混合精度、驻留积分和生产性能测量。1e9 的单对力检查属于该诊断核的主动拒绝范围，未实现或声称通过 int64 累加溢出门禁。

## 构建与核查

在该工作树中运行，使用已安装在 D 盘的 Windows Rust/MSVC/CUDA 工具链。当前编译架构为本机 RTX 5060 Ti 的 sm_120，关闭 FMA 收缩。

```powershell
. ./scripts/enter-build.ps1
cargo build --release -p dynamol-cli --features cuda --locked --offline
& "$env:CARGO_TARGET_DIR/release/dynamol.exe" point cuda-f64 examples/dimer.lj
cargo test --release --workspace --all-features --locked --offline -- --nocapture
cargo clippy --release --workspace --all-targets --all-features --locked --offline -- -D warnings
python -B verification/verify_cuda.py
```

`verify_cuda.py` 对 S0/S1/S2/S3、三种截断逐项比较 CPU、Oracle 和独立 65 位解析力，Force-switch 增加高精度仿射盒微扰维里核查。每个单点独立运行三次检查文本输出字节，另核查两个错误场景的非零退出码和索引。三次单点复现的结果仅覆盖静态输出；5000 步动力学确定性门禁尚未运行。

跨引擎入口为 `verification/compare_gromacs.py --gmx <GROMACS 2026程序> --backend cuda-f64`。它真实运行 GROMACS，并保留两种盒、三种截断的输入、日志、逐原子力、维里和程序哈希。本机实测通过 WSL GROMACS 2026.3 double 与 Windows CUDA 程序互操作完成，不作为同平台性能测试。

## 后续工作

M0 的原始 G1、FL-002 和 FL-003 仍阻塞正式验收。下一步实现按空间排序的分簇邻居表，再推进 f32/int64、原子溢出检测与驻留积分。S4/S5 精度、三次 5000 步、软核最小化、百万步 NVE、RDF 和同条件性能均待执行。软核形式与混合精度误差预算先经规范审阅。
