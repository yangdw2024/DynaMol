# HeddleMD、GROMACS 与本地项目综合调研

日期：2026-11-24（America/Phoenix）。任务目标是为 DynaMol 从头开发自己的分子动力学引擎寻找参考，不是给现有图形界面包装一个 GROMACS 执行器。

## 1. 结论与建议

推荐 DynaMol 的近期技术路线维持“Rust 自主控制和科学状态核心 + 可独立验证的 f64 CPU 参考实现 + CUDA C/C++ GPU 计算后端”。界面层可参考现有 React/TypeScript、Tauri/Electron 工程，不应决定模拟核心的数据模型。该方案与 CalChem 和 MolForge 的工程经验兼容，但具体性能、开发成本和不同 GPU 的可移植性均须以后续测量为准。

产品切口建议聚焦有机光伏薄膜形成与蒸发：将精确可验证的 MD 引擎，与溶剂蒸发、薄膜边界及分析衔接；先做可复现的最小系统，再逐项支持实际 PM6/L8B/溶剂体系的物理特性。HeddleMD 是值得对照的同类引擎；GROMACS 是算法、格式和外部数值基准；现有 GUI/Studio 是工作流设计及失败案例来源。

## 2. HeddleMD 的位置和更新情况

公开仓库：https://github.com/MolSSI/heddlemd

- 默认分支最后提交：2026-10-15 04:03:44 UTC，即 2026-10-14 21:03:44 用户时区，提交 0f061b2c。变更为开发环境模板与启动脚本，未涉及 src 或 kernels。
- src 路径最近提交：2026-07-22 21:18:50 UTC，提交 4fe36b42。kernels 路径最近提交：2026-07-20 19:58:08 UTC，提交 631936ef。
- 核查时仓库未归档，公开 API 未返回 tags 或 releases。GitHub 的 updated_at 会受元数据活动影响，不能替代源码提交时间。上述结果支持“最近几个月 MD 代码更新较少”，不支持“作者已经停止维护”的结论。
- 从仓库说明看，项目采用 Rust 控制层与 NVIDIA CUDA 计算，定位为单 NVIDIA GPU MD，引擎计算主要使用单精度。其可重复性约束与 GPU 型号、执行路径等条件有关；同条件逐位一致本身不等于物理正确。此次未运行 HeddleMD，未验证其实际功能、性能或精度。
- 项目 README 自述支持 NVE/NVT/NPT、LJ 与 SPME 长程静电、键角及周期二面角、排除和缩放的 1-4 项、SHAKE/RATTLE、SETTLE 以及正交/三斜周期盒；还有运行前 lint 和径向分布函数分析。这些表述说明其目标功能已相当广，不宜只把它当作简单的 LJ 玩具。实际实现范围、数值质量和对本项目的直接适配情况需逐项复核；用户的薄膜 3dc、墙势和蒸发流程是否支持，本次未完成代码级确认。

值得参考：Rust/CUDA 边界、数据布局、可重现模式、测试组织。需要独立决策：增设 f64 CPU 数值参照、从一开始明确多组分拓扑和薄膜场景。若直接使用第三方代码，应先逐文件确认 BSD-3-Clause 条款及依赖；本调查不等于代码授权审查。

活动证据：https://github.com/MolSSI/heddlemd/commit/0f061b2caffb6202ab0cf48cbc8ffc3330fe7dc9
内核提交：https://github.com/MolSSI/heddlemd/commit/631936ef1657c660847cc730444b14a470fb0d7a

## 3. GROMACS 官方资源及推荐阅读路径

截至本次查询，官方 2026.4 下载页提供源码及对应回归测试包：https://manual.gromacs.org/2026.4/download.html

Zenodo 2026.4 源码记录，发布日期 2026-10-02，DOI 10.5281/zenodo.23102386：https://zenodo.org/records/23102386

用户给出的 Zenodo 社区动态列表未能完整读取；上述版本事实由可访问的具体条目和官方页面交叉核实，不能据此宣称检查过社区全部记录。GitHub 仓库用于源码浏览，开发协作与问题跟踪以项目公布的 GitLab 为准：https://github.com/gromacs/gromacs

按 2026.4 标签建议从下列代码阅读“职责”和“科学约定”，而不是把一个复杂文件视为独立算法教程：

| 模块 | 作用 | 官方源码 |
|---|---|---|
| mdrun/runner.cpp | 模拟运行的组织和资源配置 | https://github.com/gromacs/gromacs/blob/v2026.4/src/gromacs/mdrun/runner.cpp |
| modularsimulator/propagator.cpp | 推进过程中的位置与速度更新 | https://github.com/gromacs/gromacs/blob/v2026.4/src/gromacs/modularsimulator/propagator.cpp |
| nbnxm/nbnxm.cpp 和 CUDA 目录 | 邻近非键相互作用及 GPU 内核组织 | https://github.com/gromacs/gromacs/blob/v2026.4/src/gromacs/nbnxm/nbnxm.cpp |
| ewald/pme.cpp | PME 长程静电的主要组织 | https://github.com/gromacs/gromacs/blob/v2026.4/src/gromacs/ewald/pme.cpp |
| listed_forces/bonded.cpp | 键合项和列出相互作用 | https://github.com/gromacs/gromacs/blob/v2026.4/src/gromacs/listed_forces/bonded.cpp |
| gmxpreprocess 与 topology | 拓扑/参数预处理和内部表示 | https://github.com/gromacs/gromacs/tree/v2026.4/src/gromacs/gmxpreprocess |
| fileio/groio.cpp、checkpoint.cpp | 结构文件和检查点处理 | https://github.com/gromacs/gromacs/blob/v2026.4/src/gromacs/fileio/checkpoint.cpp |

源代码树和所查看的子模块目录保存在 07_GROMACS2026_4源码目录.json 和 07c_GROMACS子模块源码目录.json。GROMACS 采用 LGPL-2.1-or-later；若复制或链接其代码，必须针对具体文件和分发方式核查许可义务。只研究公开算法并独立实现，不代表所有许可问题自动消失；不要不加审查地混入源码。

## 4. 五个本地参考目录

| 目录 | 已核实定位 | 借鉴价值与边界 |
|---|---|---|
| E:\YDW\GROMACS-GUI | Python/PyQt5 前端，调用外部 GROMACS；Git master aa537c6 | 参考输入、配置与工作流，不能视为自主 MD 内核 |
| E:\YDW\GROMACS-GUI-master | 无 Git 工作区的另一份前端 | 排除 Git 和常见缓存后，152 个同路径文件比较无内容差异，150 个只有换行形式差异；不推断被排除文件，不删除任一目录 |
| D:\YDW\Trae_Gromacs | Python/PyQt5 前端，开发分支 dev 1cfff55；存在未跟踪内容 | 参考蒸发等领域工作流；按 Z 删除和多段溶剂拓扑更新存在已复现风险，详见 08 文档；保留现有工作区 |
| D:\YDW\GROMACS-Studio | Rust/Tauri 2、React/TypeScript 工作台，main d2184fa | 参考命令编排、作业和桌面桥接；仍调用外部 GROMACS；多段同名溶剂更新存在已复现风险 |
| E:\YDW\Trae_gromacs_data | 按模拟任务分目录的实际结构、拓扑、轨迹与日志数据 | 提供真实场景及基准候选；数据只读，本次未用其重新运行 MD |

Studio 当前源码已有对 Step= 的解析和可选磁盘快照；其 2026-11-18 旧审核文档早于部分后续更改，不能直接用旧结论判定当前源码。当前源码中作业执行报告仍明确科学验证未执行；进程退出成功也不等同于体系收敛或物理结果正确。本次没有重新测试当前打包应用。

Studio README 与部分 Cargo 清单对许可证的声明不一致；在跨项目复制、发布相关代码前应澄清实际授权。两个 GUI 目录的精确比较范围、结果及脚本见 07_两份GUI源码比对.json 和同名 Python 脚本。Trae_Gromacs 部分旧文档与当前配置有出入，例如 MAXWARN 当前默认值应以源码为准。

## 5. 真实体系对引擎设计的约束

选取 E:\YDW\Trae_gromacs_data\003_sa02 进行只读核查。evap_100.top 的组成依次是 PM6-5 40、CF 2500、L8B 197、DIO 47、CF 15000。按 ITP 展开共 158,023 原子；所核对的两个 GRO 文件原子数及逐项残基名/原子名与该展开一致。核查不涵盖力场科学有效性，历史 TPR 的输入文件谱系尚未确认。

从 npt_sa01.mdp 及历史日志可识别出的要求：

- 周期边界 pbc=xy，两面 9-3 墙势，PME，ewald-geometry=3dc 且 wall-ewald-zfac=3。3dc 是三维倒空间求和并加 Z 向薄层修正，不能简单叫作真正二维 PME。
- integrator=md 即 leap-frog，dt=0.002 ps；比较时要核对半步速度、耦合状态以及实际运行参数。不同积分器在恰当对齐且特定条件下可对应，但耦合时不应期待用同一初始文件产生逐帧相同轨迹。
- 约束 h-bonds，日志中使用 LINCS；温度控制为 V-rescale，压力为半各向异性 C-rescale，并涉及色散修正。这些均是后续与历史流程可比的必要模型条件，不能只实现普通 3D NVE 就声称兼容。
- 分子原子有非整数部分电荷；存在分子内排除与 1-4 pairs、二面角 function 4 和 function 9 的多项。必须按拓扑预处理后的定义处理实际参数、组合规则及缩放，不能凭常见力场习惯硬设。
- 日志里的自动邻域缓冲和 PME 调优会使实际运行设置不同于输入 MDP 中初始值；比较时应记录实际设置、精度和误差容限。

历史 npt_sa01.log 记录 GROMACS 2026.3、RTX 5060 Ti、100,000 步完成及约 36.154 ns/day。它只是当时具体配置下的历史记录，并非本次复测、科学收敛证明或 DynaMol 性能对比。日志中的 GPU wait 分类包含等待，不能直接解释为相同百分比的纯数据拷贝开销。

模型说明：https://manual.gromacs.org/2026.4/user-guide/mdp-options.html
积分器说明：https://manual.gromacs.org/2026.4/reference-manual/algorithms/molecular-dynamics.html

## 6. 拟定的 DynaMol 分阶段实现和验收

这是一条建议路线，不代表功能已经实现，时间与性能目标暂不作承诺。

### P0：可信的最小计算内核

定义原子/分子/拓扑/体系状态、nm-ps-kJ mol⁻¹-e 的内部单位、f64 参考计算、三维周期盒、Lennard-Jones、简单积分和基本轨迹/日志。支持明确的参数来源，禁止在底层借用 MolForge 的整数形式电荷表示部分电荷。

每个势函数先用解析例子和坐标微扰有限差分核对力，检查 Newton 第三定律、周期平移和 NVE 能量随步长收敛；用小体系对照 GROMACS 同模型的能量和逐原子力。Velocity Verlet 可作为首个教学与验证积分器，但不是历史样本的同一积分器。

### P1：GPU 与有机分子力场

在相同物理模型和参数下引入 CUDA 的邻居列表、短程作用、键角和多项二面角、排除及 1-4 项。GPU 输出与 f64 CPU 在预先规定的绝对/相对误差下比较；测试边界、重排、极端密度及不同规模，并明确 f32/f64/混合精度模式。实现 leap-frog 并测试半步状态约定；功能支持必须逐项验证。

### P2：长程、约束与薄膜

依次实现或明确设计 PME、3dc 薄层修正、9-3 墙势、相关力与 virial、LINCS 或有文献和对照支撑的约束方案，以及需要的恒温/恒压算法。每项分别建立小系统单点力、能量、边界和有限差分或独立解析基准，再做耦合验证；不要把普通三维 PME 当作薄膜实现。

### P3：真实工作流与科学验收

实现安全的多段溶剂蒸发、状态转换与检查点、可追溯输出和恢复；严格限制支持范围，逐步引入实际体系。先准备小型、可公开的缩减体系，再与同版本 GROMACS 在相同力场、边界、积分器、精度、初始状态和统计定义下比较。单点比较能量分项/逐原子力/virial；短时间比较约束、能量漂移；长时间比较密度、温度、压强及相关结构分布并估计不确定度。混沌动力学下不以长期轨迹逐帧相同为验收条件。158,023 原子体系是最终候选基准，而不是 MVP 承诺。

## 7. 状态与证据边界

本次未修改五个参考目录，未安装软件，未启动实际 MD 或给出性能/科学正确性的当前验收。两处缺陷均由隔离合成样本复现；真实历史结果受影响与否尚未核查。具体操作、证据及回滚边界见 10_操作与证据记录.md。

