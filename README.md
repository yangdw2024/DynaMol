# DynaMol

M0 的单组分 Lennard–Jones CPU 原型，支持单点计算和固定盒 NVE 动力学。输入静态坐标后，用 Rust CPU 邻居表或独立的双循环 Oracle 计算势能、逐原子力和三乘三对维里。构建、示例与测试均可离线运行。

当前执行路线见 [实施总纲](规划/2026-11-26_DynaMol实施总纲.md)，本轮进展与证据见 [实施记录](docs/2026-11-26_实施/状态与操作记录.md)。M0 仍处于待验收状态。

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

完整 M0 裁决入口如下。它保留每条命令的输出、源码与程序哈希、C 盘 USN 增量和未关闭账本项。现行 G1 未通过时返回非零退出码。C 盘记录没有进程归属信息，按已知产物名称检查，同时保存完整增量供复查。

```powershell
./scripts/verify.ps1
```

单项核查命令如下。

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

## 输入核查与审计材料

`verification/audit_gromacs_inputs.py --top <top> --gro <gro> --mdp <有效mdp>` 只读核查直接 include、分子区段、原子标签及中性分子电荷。稳定身份按坐标行序与拓扑展开建立，保留 GRO 显示编号和重复分子区段。它输出来源哈希，遇到中性残差给出 `REQUIRES_REVIEW`，尚未覆盖完整力场语义。

`verification/export_audit.py <M0运行目录/report.json>` 生成带 SHA-256 的独立审阅包，要求当前源码和 Git HEAD 与实测一致。材料保留原始失败，审阅包生成不会关闭账本。

## 候选版本与恢复

`candidate/m0` 保存 M0 候选与验证设施，`prototype/m1` 的工作树位于 `.cache/worktrees/m1`。该原型加入独立的 f64 CUDA 小体系单点路径，具体入口及已核查范围见该工作树的 `docs/M1_PROTOTYPE.md`。正式 M1 继续依赖 M0 结案。

开工前快照位置记录在 `.cache/implementation-current.txt`。恢复命令只接受新的 D/E 盘候选目录，逐文件验证 SHA-256，失败保留现场。

```powershell
./scripts/restore-candidate.ps1 -Snapshot (Get-Content .cache/implementation-current.txt) -Destination E:/YDW/DynaMol/.cache/runs/restore-candidate-new
```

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
