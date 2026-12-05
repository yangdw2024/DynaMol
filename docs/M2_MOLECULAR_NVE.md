# 零部分电荷分子 NVE 候选

在已支持的分子拓扑上，`molecular-nve` 用固定周期盒、逐原子质量和 GRO 全步速度推进 velocity-Verlet。适用于所有原子部分电荷都为零的无约束三维体系。支持普通 LJ 三种截断方式、分子排除、显式或生成 LJ-14、键、角、周期 proper 和 improper。CPU 与 Oracle 各自计算非键力，两者均复用 CPU 解析键合力。构型误差和退化键合几何沿用单点入口的诊断。

在工作树根目录用以下 PowerShell 命令运行已经带速度的三斜盒样例。步长单位为 ps；这里的 0.001 ps 等于 1 fs。

```powershell
$env:CARGO_HOME = 'D:\cargo'
$env:RUSTUP_HOME = 'D:\rustup'
. ./scripts/enter-build.ps1
cargo build --release --offline -p dynamol-cli
$exe = Join-Path $env:CARGO_TARGET_DIR 'release/dynamol.exe'
$case = 'verification/fixtures/molecular-nve/generated-skew'
& $exe molecular-nve cpu --gro "$case/frame.gro" --top "$case/system.top" --cutoff 1 --modifier force-switch --switch 0.8 --dt 0.001 --steps 32 --stride 4
```

每行 JSON 对应一个完整步，含未折回盒内的笛卡尔坐标（nm）、同一时刻的速度（nm/ps）、势能、动能、总能（kJ/mol）和总动量（amu·nm/ps）。保留输入的质心运动。默认每步输出；首末帧总是输出，零步只输出初帧。消费者应检查进程退出码、末步号与采样序列。积分途中失败返回非零并标明步号，先前成功的帧可留在输出中。

当前拓扑、质量、排除和 1–4 参数在启动时展开。CPU 在 NVE 初始化时构建带位移检查的 Verlet 候选表，并缓存混合 LJ 势函数；坐标超过半 skin 时重建候选表，每步仍按当前最小镜像和物理 cutoff 精确筛选。Oracle 每次枚举全部原子对。每步使用上一步末态的力做第一次半步速度更新，仅对新位置求力一次。

## 验证和恢复状态

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$run = Join-Path $env:TEMP 'molecular-nve-checks'
New-Item -ItemType Directory -Force $run | Out-Null
python -B verification/molecular_nve_gromacs.py compare --compact --binary $exe --reference verification/fixtures/molecular-nve
python -B verification/verify_molecular_nve_restart.py --binary $exe --temp-root $run
python -B verification/verify_molecular_nve_order.py --binary $exe --output $run --replicas 1
python -B verification/verify_molecular_nve_order.py --binary $exe --output $run --replicas 2
```

两套 GROMACS 2026.3 double 参考各有 33 帧，含不同质量、跨面运动、正交/三斜盒及两种 LJ-14 参数来源。精简参考保留文本输入与逐帧真值，以及原始 TPR、TRR、EDR 的散列。用脚本的 `generate` 模式可以从已安装的双精度 GROMACS 重新生成完整参考。

固定盒的无约束状态可通过同一拓扑和精确的坐标、全步速度重新启动。重启回归从跨面后的第 35 步导出高精度 GRO，逐分量检查十进制往返后与原 binary64 值相等，再用普通 CLI 继续；新进程从步号 0 计时。标准三位小数坐标的 GRO 会损失初态精度。分子时间反演回归从第 64 步翻转全部速度后返回初态。

收敛试验分别用 10 和 80 个原子，固定初态和采样时刻，以 0.5、0.25、0.125 fs 三种步长各跑 10 ps，比对总能量的标准差。另以 1 fs 各跑 100 ps，报告总能对时间的最小二乘斜率绝对值除以初始两倍动能。该试验为中性样例的候选诊断。冻结门槛和物理审阅状态见根目录验收文件和账本。
