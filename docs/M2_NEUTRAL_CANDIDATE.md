# 中性分子完整单点候选

命令合成四类键合项、普通多类型 LJ 和 LJ-14，输出每项及总能量、全部力和内部维里。当前覆盖三维周期、零部分电荷、无约束静态构型。组合规则为 2。普通 LJ 支持 plain、shift 和 force-switch，LJ-14 使用其已解析参数、保留原始项并单独求和。[分子相互作用约定](https://manual.gromacs.org/documentation/2026.3/reference-manual/topologies/molecule-definition.html)

```powershell
& ./.cache/cargo_target/release/dynamol.exe molecular-point cpu --gro verification/fixtures/molecular/explicit-force-switch/frame.gro --top verification/fixtures/molecular/explicit-force-switch/system.top --cutoff 1 --modifier force-switch --switch 0.8
```

把 backend 参数 cpu 改为 oracle 可使用独立全原子对非键参考。CPU 使用已有分数空间网格、排序候选和二分排除查找，Oracle 直接枚举所有 i<j、扫描排除行，并独立求幂函数和切换项。两者共享输入的数据定义及合法性检查。键合贡献在两个命令中都来自现有解析候选，对其独立性检查由 Python 的高精度标量微分承担。JSON 的 nonbonded_backend 与 bonded_backend 分别记录这两部分。

普通 LJ 按截止半径与 modifier 求值。LJ-14 超过普通截止半径时仍保留贡献。普通对的排除由实例化模板输入决定，特殊对保持独立累加，因此 nrexcl 和显式排除应据实际拓扑核对。分子实例共享类型和模板，当前在调用非键内核前展开全局原子类型、排除行与特殊对列表。JSON 的 scope 为 neutral_molecular_candidate。

cutoff 必须为有限正数，严格小于规约盒最小对角半长。force-switch 的起始半径须在零与 cutoff 之间。非零部分电荷会返回错误。特殊对连线及键合几何沿用候选的唯一短镜像范围，详细退化行为见键合候选说明。完整带电体系、约束、墙和薄层边界需后续物理实现及验收。

以下两条命令复跑独立 GROMACS 对照与 75 位总标量势微分。后者需要既有 mpmath，临时目录必须位于 D/E。前者同时比较 CPU/Oracle 非键路径。固定输入包含显式和生成特殊对、三种普通 LJ modifier、超过普通截断的特殊对，以及高倾斜三斜盒。

```text
python -B verification/verify_molecular.py --binary .cache/cargo_target/release/dynamol.exe --reference verification/fixtures/molecular
python -B verification/verify_molecular_reference.py --binary .cache/cargo_target/release/dynamol.exe --reference verification/fixtures/molecular --temp-root .cache/tmp
```

需要重建外部参考时，将 GROMACS 2026.3 double 的可执行文件传给 generate_molecular_reference.py，并指定新的隔离输出目录。生成器保留零步 TPR、TRR、EDR、日志、逐原子力和分项能量。当前比较预算沿用候选参考实验的绝对 1e-9，不替代冻结的 M0/M1 验收。
