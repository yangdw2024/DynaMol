# GRO 与分子拓扑检查

从工作区根目录构建 `cargo build --release -p dynamol-cli --locked`。Windows 使用仓库的 `scripts/enter-build.ps1` 设置 D/E 盘工具和缓存。检查已随仓库提供的十原子 A/B/A 样本可运行下列命令。

```powershell
& ./.cache/cargo_target/release/dynamol.exe inspect --gro verification/fixtures/m2/explicit/frame.gro --top verification/fixtures/m2/explicit/system.top --atom 9
```

命令输出 JSON。每段的 `atom_numbers` 是从 1 开始、两端包含的原子编号。重复出现的分子类型各占一段。`--atom N` 可查看该原子的从零开始的内部索引、所属分子、局部编号、坐标、可选速度以及相互作用关联的全局原子号。GRO 的 `gro_display_id` 仅记录原文件的五列标签。`--details` 增加模板的全部参数、源文件行和坐标/速度 SHA-256。原始文件散列对文件字节求值，坐标和速度的散列分别按展开顺序串联 XYZ 的小端 f64，并把负零归一化为正零。

| 输入 | 当前支持范围 |
| --- | --- |
| GRO | 单帧定宽原子行，坐标以 nm 表示，可选速度以 nm/ps 表示。坐标精度及速度存在性须在一帧内一致。三值或 GROMACS 顺序的九值盒，支持仓库 Cell 可表示的三斜取向 |
| TOP/ITP | 单态原子、原子类型、分子模板、重复分子段、`nrexcl`、显式排除、根目录内带引号的相对包含。复杂预处理可先由 `gmx_d grompp -pp resolved.top` 展开，平铺输入的来源行对应展开文件 |
| 力场参数导入 | `nbfunc=1`、组合规则 2、A 类粒子。带参数的 `bonds/1`、`angles/1`、`dihedrals/9,4` 和 `pairs/1`。缺参的 `pairs/1` 需要 `gen-pairs=yes`。多项二面角保留各行。原子质量和电荷取自显式值或类型默认值 |
| 诊断 | 检查展开数目与 GRO 原子和残基名称。未实现的函数、宏、类型覆盖和 B 态参数均产生错误。命令只作静态检查，参数和角度保留输入单位 |

独立核对时，用同一坐标和拓扑生成无约束、保留输入速度的零步 TPR，保存 `gmx_d dump -s inspection.tpr` 的标准输出。将 `inspect --details` 的 JSON 和 dump 文件传给验证脚本。

```text
python -B verification/compare_topology.py import.json dump.txt
```

验证器检查有序分子段、局部原子属性、原子元组、各项参数及排除关系，并用 GROMACS 的 C6/C12 表核对 1–4 参数。坐标及速度指纹比较要求 dump 的显示精度能还原原始 GRO 数字。键合参数比较使用各个 dump 字段的实际打印精度。来源拓扑中的零幅周期二面角与 TPR 实际省去的行分列保留。分子受力与积分使用各自后续的科学验证流程。

`--details` 的 `normalized_templates` 给出可供后端使用的归一化数据。`exclusions[i]` 是第 i 个模板原子的有序排除索引，含自身，采用零基编号。集合合并了 `nrexcl` 键图距离和显式排除，并按模板复用。`pairs` 保留原始行的方向、次序、重复项及源位置，每条给出 σ、ε、C6/C12 和 explicit/generated 来源。生成参数按组合规则 2 计算并应用 `fudgeLJ`，显式参数直接使用。缺参 pair 本身不创建键图连接或额外排除。`--atom N` 的 `excluded_atom_numbers` 与 `resolved_pairs` 将模板数据转换为当前分子实例的全局一基编号。摘要中的 `excluded_unordered_nonself_pairs` 统计每个模板的无序、非自身排除对数。
