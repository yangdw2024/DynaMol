# DynaMol 物理规范与数值契约（PHYSICS_SPEC.md）

* **适用范围**：M0（CPU 参考核）至 M3（完整有机力场、SPME 与二维薄膜静电体系）
* **规范状态**：冻结基线（v2.0）。任何实现代码（`dynamol-core` / `dynamol-cpu` / `dynamol-cuda`）必须严格遵循本文档的单位制、符号约定与数学定义；未写入本规范的近似公式禁止私自引入。

---

## 1. 内部单位制与物理常数

DynaMol 内部统一采用与 GROMACS 完全一致的**分子动力学自然单位制**，使牛顿运动方程 $\mathbf{F} = m\mathbf{a}$ 与动能公式 $E_k = \frac{1}{2}mv^2$ 的单位换算系数恒等于 $1$。

### 1.1 基本与导出单位

| 物理量 | 内部单位 | 符号 | 与 SI 换算关系 |
| :--- | :--- | :--- | :--- |
| 长度 | 纳米 | $\text{nm}$ | $1\ \text{nm} = 10^{-9}\ \text{m}$ |
| 时间 | 皮秒 | $\text{ps}$ | $1\ \text{ps} = 10^{-12}\ \text{s}$ |
| 质量 | 原子质量单位 | $\text{amu}$ ($\text{u}$) | $1\ \text{amu} = 1.66053906660 \times 10^{-27}\ \text{kg}$ |
| 能量 | 千焦每摩尔 | $\text{kJ/mol}$ | $1\ \text{amu}\cdot\text{nm}^2/\text{ps}^2 \equiv 1\ \text{kJ/mol}$ |
| 速度 | 纳米每皮秒 | $\text{nm/ps}$ | $1\ \text{nm/ps} = 1000\ \text{m/s}$ |
| 力 | 千焦每摩尔纳米 | $\text{kJ/(mol}\cdot\text{nm)}$ | $1\ \text{kJ/(mol}\cdot\text{nm)} = 1.66053906660 \times 10^{-12}\ \text{N}$ |
| 电荷 | 元电荷 | $e$ | $1\ e = 1.602176634 \times 10^{-19}\ \text{C}$ |
| 温度 | 开尔文 | $\text{K}$ | SI 基本单位 |
| 压强 | 巴 | $\text{bar}$ | $1\ \text{bar} = 10^5\ \text{Pa} = 0.0602214076\ \text{kJ/(mol}\cdot\text{nm}^3)$ |

### 1.2 锁定物理常数（CODATA 2018/2022，对齐 GROMACS 2026）

* **阿伏伽德罗常数**：$N_A = 6.02214076 \times 10^{23}\ \text{mol}^{-1}$（精确值）
* **玻尔兹曼常数**：$k_B = 0.00831446261815324\ \text{kJ/(mol}\cdot\text{K)}$
* **真空介电库仑常数**：
  $$f_{\text{elec}} = \frac{1}{4\pi\varepsilon_0} = 138.935457644382\ \text{kJ}\cdot\text{nm}/(\text{mol}\cdot e^2)$$
* **压强换算常数**：
  $$1\ \text{kJ/(mol}\cdot\text{nm}^3) = 16.6053906660\ \text{bar}$$

### 1.3 外部系统边界单位换算（CalChem / MolForge）

所有外部输入必须在 `dynamol-topo` 入口层一次性转换为内部单位，`dynamol-core` 禁止出现条件单位分支：
* **CalChem 量化接口**：$1\ \text{Bohr } (a_0) = 0.0529177210903\ \text{nm}$；$1\ \text{Hartree } (E_h) = 2625.4996394799\ \text{kJ/mol}$。
* **MolForge 建模接口**：$1\ \text{\AA} = 0.1\ \text{nm}$；离散整数形式电荷必须映射为连续部分电荷 $q_i \in \mathbb{R}$，加载时执行电中性审计（单分子或中性体系总电荷偏差 $\vert{}\sum q_i\vert{} < 10^{-6}\ e$）。

---

## 2. 模拟盒与三斜周期边界条件（Triclinic PBC）

### 2.1 盒矩阵约定

模拟盒由三个基矢量 $\mathbf{a}, \mathbf{b}, \mathbf{c}$ 构成的 $3\times 3$ 矩阵 $\mathbf{H} = [\mathbf{a}, \mathbf{b}, \mathbf{c}]$ 表示。统一采用 **GROMACS 下三角约定**（可通过刚体旋转将任意三斜晶胞化为此标准形式）：

$$\mathbf{H} = \begin{pmatrix} a_x & b_x & c_x \\ 0 & b_y & c_y \\ 0 & 0 & c_z \end{pmatrix}$$

强制几何约束条件：
1. 正定体积：$a_x > 0,\ b_y > 0,\ c_z > 0$，盒体积 $V = \det(\mathbf{H}) = a_x b_y c_z$。
2. 倾斜度规约（Skew Bounds）：
   $$\vert{}b_x\vert{} \le \frac{1}{2}a_x, \quad \vert{}c_x\vert{} \le \frac{1}{2}a_x, \quad \vert{}c_y\vert{} \le \frac{1}{2}b_y$$
   若输入晶胞超出上述倾斜范围，预处理阶段必须通过晶格矢量整数线性组合（如 $\mathbf{b}' = \mathbf{b} - \text{round}(b_x/a_x)\mathbf{a}$）执行约化。

### 2.2 坐标映射与最小镜像约定（MIC）

* **主晶胞坐标包裹（Coordinate Wrapping）**：
  给定笛卡尔坐标 $\mathbf{r}$，分数坐标 $\mathbf{s} = \mathbf{H}^{-1}\mathbf{r}$，主晶胞内包裹坐标为：
  $$\mathbf{s}_{\text{wrap}} = \mathbf{s} - \lfloor \mathbf{s} \rfloor \in [0, 1)^3, \quad \mathbf{r}_{\text{wrap}} = \mathbf{H}\mathbf{s}_{\text{wrap}}$$
  同时必须单独维护整数晶格镜像计数器 $\mathbf{n}_i \in \mathbb{Z}^3$，确保任意时刻可重构连续未包裹坐标 $\mathbf{r}_i^{\text{unwrap}} = \mathbf{r}_{i,\text{wrap}} + \mathbf{H}\mathbf{n}_i$（扩散系数与 `3dc` 偶极矩计算强制依赖未包裹坐标）。

* **位移矢量符号约定**：
  定义粒子 $i$ 相对于粒子 $j$ 的最小镜像位移矢量为：
  $$\mathbf{r}_{ij} = \mathbf{r}_i - \mathbf{r}_j$$
  则两体中心势 $U(r_{ij})$（$r_{ij} = \Vert{}\mathbf{r}_{ij}\Vert{}$）对粒子 $i$ 的作用力为：
  $$\mathbf{F}_{ij} = -\nabla_{\mathbf{r}_i} U(r_{ij}) = -\frac{1}{r_{ij}}\frac{dU(r_{ij})}{dr_{ij}}\mathbf{r}_{ij}, \quad \mathbf{F}_{ji} = -\mathbf{F}_{ij}$$

* **三斜最小镜像算法（精确版）**：
  对于满足规约条件且截断半径满足 $r_c < \frac{1}{2}\min(a_x, b_y, c_z)$ 的三斜盒，分数空间近邻筛选后需在整数偏移集合 $\delta \mathbf{n} \in \{-1, 0, 1\}^3$ 中取使 $\Vert{}\mathbf{H}(\Delta\mathbf{s} - \delta\mathbf{n})\Vert{}^2$ 最小的镜像（对于正交盒退化为 $\delta\mathbf{n} = \text{round}(\Delta\mathbf{s})$）。

---

## 3. 短程非键相互作用：Lennard-Jones 与截断切换（M0–M2）

### 3.1 12-6 LJ 势与组合规则

$$V_{\text{LJ}}(r) = 4\varepsilon_{ij}\left[\left(\frac{\sigma_{ij}}{r}\right)^{12} - \left(\frac{\sigma_{ij}}{r}\right)^6\right] = \frac{C_{12,ij}}{r^{12}} - \frac{C_{6,ij}}{r^6}$$

支持两种标准组合规则：
* **Lorentz-Berthelot（GAFF2 / AMBER / CHARMM）**：$\sigma_{ij} = \frac{1}{2}(\sigma_i + \sigma_j)$，$\varepsilon_{ij} = \sqrt{\varepsilon_i \varepsilon_j}$。
* **Geometric（OPLS-AA）**：$\sigma_{ij} = \sqrt{\sigma_i \sigma_j}$，$\varepsilon_{ij} = \sqrt{\varepsilon_i \varepsilon_j}$。

### 3.2 截断与平滑切换函数（严格对齐 GROMACS `vdw-modifier`）

设截断半径为 $r_c$，切换起始半径为 $r_1$（$0 < r_1 < r_c$）。对于幂次项 $\Phi_\alpha(r) = r^{-\alpha}$（$\alpha \in \{6, 12\}$）：

1. **Plain Cutoff（`None`，用于 M0 单点解析比对）**：
   $$V_{\text{LJ}}^{\text{cut}}(r) = \begin{cases} V_{\text{LJ}}(r), & r < r_c \\ 0, & r \ge r_c \end{cases}$$
2. **Potential-Shift（`Potential-shift-Verlet`，GROMACS 默认）**：
   $$V_{\text{LJ}}^{\text{shift}}(r) = \begin{cases} V_{\text{LJ}}(r) - V_{\text{LJ}}(r_c), & r < r_c \\ 0, & r \ge r_c \end{cases}$$
   力表达式在 $r < r_c$ 区间与无偏移形式完全一致。
3. **Force-Switch（`Force-switch`，用于高精度 NVE 能量守恒）**：
   在切换区 $r_1 < r < r_c$ 内对径向力分量引入三次多项式平滑，保证势能与力在 $r_1$ 和 $r_c$ 处均 $C^2$ 连续：
   $$A_\alpha = -\frac{\alpha\left[(\alpha + 4)r_c - (\alpha + 1)r_1\right]}{r_c^{\alpha+2}(r_c - r_1)^2}, \quad B_\alpha = \frac{\alpha\left[(\alpha + 3)r_c - (\alpha + 1)r_1\right]}{r_c^{\alpha+2}(r_c - r_1)^3}$$
   $$C_\alpha = \frac{1}{r_c^\alpha} - \frac{A_\alpha}{3}(r_c - r_1)^3 - \frac{B_\alpha}{4}(r_c - r_1)^4$$
   分段势函数 $\tilde{\Phi}_\alpha(r)$ 与径向导数 $-\frac{d\tilde{\Phi}_\alpha}{dr}$ 为：
   $$\tilde{\Phi}_\alpha(r) = \begin{cases} \dfrac{1}{r^\alpha} - C_\alpha, & r \le r_1 \\ \dfrac{1}{r^\alpha} - \dfrac{A_\alpha}{3}(r - r_1)^3 - \dfrac{B_\alpha}{4}(r - r_1)^4 - C_\alpha, & r_1 < r < r_c \\ 0, & r \ge r_c \end{cases}$$
   $$-\frac{d\tilde{\Phi}_\alpha(r)}{dr} = \begin{cases} \dfrac{\alpha}{r^{\alpha+1}}, & r \le r_1 \\ \dfrac{\alpha}{r^{\alpha+1}} + A_\alpha(r - r_1)^2 + B_\alpha(r - r_1)^3, & r_1 < r < r_c \\ 0, & r \ge r_c \end{cases}$$
   最终力为 $\mathbf{F}_{ij} = \left[-C_{12,ij}\frac{d\tilde{\Phi}_{12}}{dr} + C_{6,ij}\frac{d\tilde{\Phi}_6}{dr}\right]\frac{\mathbf{r}_{ij}}{r}$。

### 3.3 排除表与 1-4 相互作用（M2）

* 拓扑距离为 1（成键 1-2）和 2（键角 1-3）的原子对从非键短程对列表中严格排除。
* 拓扑距离为 3（二面角 1-4）的原子对按力场缩放因子（如 GAFF2：$f_{\text{LJ}}^{1-4} = 0.5,\ f_{\text{qq}}^{1-4} = 1/1.2 = 0.8333333333$；OPLS-AA：$f_{\text{LJ}}^{1-4} = 0.5,\ f_{\text{qq}}^{1-4} = 0.5$）单独计算。

---

## 4. 维里张量（Virial）与压强张量定义

### 4.1 内部维里张量（对齐 GROMACS 符号公约）

采用**对矢量法（Pairwise Virial）**直接累加，严禁使用单原子坐标 $\sum \mathbf{r}_i \otimes \mathbf{F}_i$（该形式在跨周期边界断键时会严重出错）：

$$\Xi_{\alpha\beta} = -\frac{1}{2} \sum_{i < j} \left(r_{ij,\alpha}^{\text{MIC}} F_{ij,\beta}\right) + \Xi_{\alpha\beta}^{\text{recip}} + \Xi_{\alpha\beta}^{3\text{dc}} + \Xi_{\alpha\beta}^{\text{constr}}$$

其中 $\alpha, \beta \in \{x, y, z\}$，$\mathbf{r}_{ij}^{\text{MIC}} = \mathbf{r}_i - \mathbf{r}_j$ 为最小镜像位移，$\mathbf{F}_{ij}$ 为 $j$ 对 $i$ 的作用力（键、角、二面角等分子内相互作用统一展开为对应原子对位移 $\mathbf{r}_{ab}^{\text{MIC}}$ 与分力 $\mathbf{F}_{ab}$ 的外积之和）。

### 4.2 动能张量与瞬时压强张量

$$\mathbf{E}_{\text{kin}} = \frac{1}{2} \sum_{i=1}^{N} m_i (\mathbf{v}_i \otimes \mathbf{v}_i)$$

$$\mathbf{P} = \frac{2}{V} \left(\mathbf{E}_{\text{kin}} - \boldsymbol{\Xi}\right), \quad P_{\text{iso}} = \frac{1}{3}\text{Tr}(\mathbf{P}) = \frac{1}{3}(P_{xx} + P_{yy} + P_{zz})$$

### 4.3 仿射盒微扰等价关系（L1 数值验收基准）

对于任意静态构型（$\mathbf{v}_i = \mathbf{0}$），施加无穷小仿射应变 $\mathbf{H}' = (\mathbf{I} + \boldsymbol{\epsilon})\mathbf{H}$ 且原子分数坐标保持不变（$\mathbf{r}'_i = (\mathbf{I} + \boldsymbol{\epsilon})\mathbf{r}_i$），总势能 $U$ 的一阶变分严格满足：

$$\Xi_{\alpha\beta} = \frac{1}{2}\left.\frac{\partial U(\boldsymbol{\epsilon})}{\partial \epsilon_{\alpha\beta}}\right\vert{}_{\boldsymbol{\epsilon}=\mathbf{0}}$$

---

## 5. 长程静电与 `3dc` 二维薄膜静电边界（M3）

### 5.1 三维平滑粒子网格 Ewald（SPME）

总静电能分解为四项：

$$U_{\text{elec}} = U_{\text{dir}} + U_{\text{rec}} + U_{\text{self}} + U_{\text{excl}}$$

1. **实空间直接项**（$r < r_c$）：
   $$U_{\text{dir}} = f_{\text{elec}} \sum_{i < j}^* q_i q_j \left[\frac{\text{erfc}(\beta r_{ij})}{r_{ij}} - V_{\text{shift}}^{\text{coul}}(r_c)\right]$$
   * Ewald 分裂参数 $\beta$ 对齐 GROMACS 2026.3：由截断半径 $r_c$ 与容差 `ewald-rtol`（默认 $10^{-5}$）反解 $\text{erfc}(\beta r_c) = \text{ewald-rtol}$ 确定（*2026-12-05 经项目负责人签批对齐*）。
   * 显式支持 `coulomb-modifier`：`None`（$V_{\text{shift}}^{\text{coul}} = 0$）与 `Potential-shift-Verlet`（$V_{\text{shift}}^{\text{coul}}(r_c) = \frac{\text{erfc}(\beta r_c)}{r_c}$，力表达式不变，对齐 GROMACS 默认）。
2. **倒空间网格项**：采用 B-样条插值（默认阶数 $p = 4$，对应三次样条）将电荷分配至 $K_x \times K_y \times K_z$ FFT 网格，经 3D 复数 FFT（CPU 用 `RustFFT`，GPU 用 `cuFFT`）乘以最优影响函数 $G_{\text{opt}}(\mathbf{k})$ 后逆变换求力。
3. **自能项与拓扑排除修正项**：
   $$U_{\text{self}} = -f_{\text{elec}} \frac{\beta}{\sqrt{\pi}} \sum_{i=1}^{N} q_i^2, \quad U_{\text{excl}} = -f_{\text{elec}} \sum_{(i,j)\in \text{excl}} q_i q_j \frac{\text{erf}(\beta r_{ij})}{r_{ij}}$$
   注：对于 1-4 缩放对，排除修正项系数为 $(1 - f_{\text{qq}}^{1-4})$。

### 5.2 `3dc` 薄膜静电修正（Yeh-Berkowitz 1999 / GROMACS `ewald-geometry = 3dc`）

* **物理定义边界**：`3dc` **不是**严格解析的二维 Ewald 求和，而是**在 $Z$ 方向扩展真空层的三维周期 SPME 基础上，解析扣除晶胞周期镜像之间沿 $Z$ 轴的偶极相互作用**。
* **几何约束**：模拟盒在 $Z$ 方向总高度 $L_z$ 必须满足 $L_z \ge 3 L_{z,\text{slab}}$（$L_{z,\text{slab}}$ 为实际有机光伏薄膜厚度），且**严禁任何粒子跨越 $z = 0$ 或 $z = L_z$ 边界**。
* **净中性体系（$\sum_{i=1}^N q_i = 0$）的 `3dc` 修正公式**：
  定义体系沿 $Z$ 轴的总电偶极矩（使用未包裹 $Z$ 坐标）：
  $$M_z = \sum_{i=1}^{N} q_i z_i$$
  `3dc` 修正势能、附加 $Z$ 向原子受力及对角维里张量贡献分别为：
  $$U_{3\text{dc}} = \frac{2\pi}{V} f_{\text{elec}} M_z^2$$
  $$F_{i,z}^{3\text{dc}} = -\frac{\partial U_{3\text{dc}}}{\partial z_i} = -\frac{4\pi}{V} f_{\text{elec}} q_i M_z, \quad F_{i,x}^{3\text{dc}} = F_{i,y}^{3\text{dc}} = 0$$
  $$\Xi_{xx}^{3\text{dc}} = -\frac{1}{2}U_{3\text{dc}}, \quad \Xi_{yy}^{3\text{dc}} = -\frac{1}{2}U_{3\text{dc}}, \quad \Xi_{zz}^{3\text{dc}} = +\frac{1}{2}U_{3\text{dc}}$$
  （推导依据：在仿射应变 $L_x \to (1+\epsilon_{xx})L_x$ 下 $V$ 增大而 $M_z$ 不变，故 $\frac{\partial U_{3\text{dc}}}{\partial \epsilon_{xx}} = -U_{3\text{dc}}$；在 $z \to (1+\epsilon_{zz})z$ 下 $M_z^2/V \propto (1+\epsilon_{zz})$，故 $\frac{\partial U_{3\text{dc}}}{\partial \epsilon_{zz}} = +U_{3\text{dc}}$。）

### 5.3 薄膜上下界面墙势（Z-Walls）

为防止分子进入真空层跨越 $Z$ 边界破坏 `3dc` 假设，在 $z = 0$（基底侧）与 $z = L_z$（顶部真空边界）配置可独立开关的 9-3 或 10-4 墙势（仅在距离墙面 $d < r_{c,\text{wall}}$ 时生效）：

$$V_{\text{wall}}^{9-3}(d) = 2\pi \rho_{\text{wall}} \varepsilon_{i,\text{wall}} \sigma_{i,\text{wall}}^3 \left[\frac{2}{15}\left(\frac{\sigma_{i,\text{wall}}}{d}\right)^9 - \left(\frac{\sigma_{i,\text{wall}}}{d}\right)^3\right] - V_{\text{wall}}^{9-3}(r_{c,\text{wall}})$$

若粒子距离墙面小于安全硬阈值 $d < 0.05\ \text{nm}$，引擎必须立即终止并报错，严禁静默穿透边界。

---

## 6. GPU 混合精度与 `int64` 定点累加安全规范（M1）

针对消费级 NVIDIA GPU（如 RTX 5060 Ti，FP64 吞吐受限）制定如下数值精度分层规范：

### 6.1 精度分层矩阵

| 计算阶段 | 内部存储/算术精度 | 规范说明 |
| :--- | :--- | :--- |
| 粒子坐标与电荷 | `float4` (`f32`) | 存主晶胞包裹相对坐标，避免大坐标下 `f32` 尾数精度丢失 |
| 短程距离与非键力 | `f32` | 使用 `rsqrtf` / 单精度乘加，发挥 100% FP32 算力 |
| 原子合力缓冲累加 | `int64` (`long long int`) | 定点缩放累加，避免多线程 `atomicAdd(float)` 非确定性与大数吃小数 |
| 维里与总势能归约 | `f64` | 块内归约后以双精度累加至全局缓冲 |
| 积分器速度与状态更新 | `f64`（或双 `f32`） | 保证百纳秒级 NVE/NVT/NPT 积分无系统性漂移 |

### 6.2 定点缩放因子与硬件溢出熔断保护

* **定点力缩放系数**：
  $$S_F = 2^{32} = 4,294,967,296\ \text{LSB} / [\text{kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-1}]$$
  最小可分辨力步长（LSB）为 $2^{-32} \approx 2.328 \times 10^{-10}\ \text{kJ/(mol}\cdot\text{nm)}$。
* **安全上限与溢出保护**：
  有符号 `int64` 最大值为 $2^{63}-1 \approx 9.22 \times 10^{18}$，对应理论最大合力为 $2.147 \times 10^9\ \text{kJ/(mol}\cdot\text{nm)}$。
  所有 CUDA 力计算核函数在执行 `atomicAdd` 前**必须执行硬件级范围哨兵检查**：
  * 设单分量安全阈值为 $F_{\text{guard}} = 1.0 \times 10^9\ \text{kJ/(mol}\cdot\text{nm)}$；
  * 若 `isnan(f_comp) || fabsf(f_comp) > F_guard`，核函数立即通过 `atomicOr(&d_status_flags, ERR_FORCE_OVERFLOW)` 置位错误标志并跳过写入，**严禁发生 `int64` 静默回绕（Wrap-around）**。
* **前置软核能量最小化（Soft-Core EM）**：
  对于由 Packmol 等工具生成的初始堆积构型，模拟启动前必须支持软核 LJ 势能最小化（软化参数 $\alpha_{\text{sc}} \in [0, 1], \lambda \in [0, 1]$）：
  $$V_{\text{LJ}}^{\text{sc}}(r; \lambda) = 4\lambda\varepsilon_{ij}\left[\frac{1}{\left(\alpha_{\text{sc}}(1-\lambda) + (r/\sigma_{ij})^6\right)^2} - \frac{1}{\alpha_{\text{sc}}(1-\lambda) + (r/\sigma_{ij})^6}\right]$$
  通过限幅最速下降（最大单步位移 $\Delta r_{\max} \le 0.01\ \text{nm}$）将体系最大原子力降至 $10^4\ \text{kJ/(mol}\cdot\text{nm)}$ 以下后，再切换至标准力场执行动力学。
* **双执行模式**：
  * `--deterministic`：强制采用有序分簇归约 + `int64` 定点累加，保证同卡同配置下逐位（Bit-exact）可复现，用于科学审计与 Bug 复现。
  * `--fast`：允许非确定性 Warp Shuffle / 浮点原子加优化，用于长时统计采样。