# DynaMol 量化验收标准（ACCEPTANCE_CRITERIA.md）

* **适用阶段**：M0（CPU 黄金参考引擎与最小闭环）与 M1（CUDA 分簇加速与混合精度后端）
* **裁决铁律**：
  1. **科学正确性一票否决**：任何功能或性能优化，只要任一项物理/数值验收指标未达标，严禁合入主分支。
  2. **禁止篡改阈值**：开发 Agent 严禁通过放宽本文档中的容差阈值或删除断言来使测试通过。
  3. **独立基准裁决**：L2 跨引擎验收数据必须由未修改的官方 `GROMACS 2026` 二进制在同一输入结构、拓扑与参数下独立生成。

---

## 1. 通用误差度量定义

设参考基准向量集合为 $\{\mathbf{X}_i^{\text{ref}}\}_{i=1}^N$，待测实现输出为 $\{\mathbf{X}_i\}_{i=1}^N$：
* **最大绝对误差（Max Abs Error）**：$\epsilon_{\text{abs},\max} = \max_{i,\alpha} |X_{i,\alpha} - X_{i,\alpha}^{\text{ref}}|$
* **相对误差（Relative Error）**：$\epsilon_{\text{rel}}(Y) = \frac{|Y - Y^{\text{ref}}|}{\max(|Y^{\text{ref}}|, 10^{-12})}$
* **均方根力误差（Force RMSD）**：
  $$\text{RMSD}(\mathbf{F}) = \sqrt{\frac{1}{3N}\sum_{i=1}^{N} \|\mathbf{F}_i - \mathbf{F}_i^{\text{ref}}\|^2}$$

---

## 2. M0 阶段验收标准（CPU 黄金参考核与双层验证闭环）

M0 交付物包含 `dynamol-core`、`dynamol-cpu`（纯 Rust `f64` + 邻居表）、独立暴力对照 `dynamol-oracle`（纯 Rust `f64` $O(N^2)$ 无网格无截断表实现）及 `dynamol-cli`。

### 2.1 存储与工具链基线门禁（M0-G0）

| 验收项 | 测试方法 | 量化通过标准 |
| :--- | :--- | :--- |
| **C 盘零污染隔离** | 监控全量编译与测试运行前后的 `C:\` 增量；检查 `CARGO_TARGET_DIR`、`TEMP`、`TMP`、`CUDA_CACHE_PATH` | 构建缓存、目标产物与测试临时文件 **100% 落盘于 D 盘或 E 盘**；`C:\` 无新增构建目录 |
| **Rust-CUDA 工具链冒烟** | 在本机 RTX 5060 Ti 上运行最小 Rust FFI 调用 `nvcc` 编译的矢量加法核函数 | 零警告编译通过，主机与设备数据往返校验误差为 `0.0` |

### 2.2 L1 数学与微积分自洽门禁（M0-G1）

测试体系：`S0_DIMER`（2 粒子）、`S1_ORTHO_64`（64 粒子正交盒）、`S2_TRICLINIC_256`（256 粒子高倾斜度三斜盒，含跨边界粒子与强排斥近距对）。

| 验收项 | 测试方法 | 量化通过标准 |
| :--- | :--- | :--- |
| **邻居表 vs 暴力 Oracle 一致性** | 对比 `dynamol-cpu`（Cell/Verlet 邻居表）与 `dynamol-oracle`（纯 $O(N^2)$ 双循环）的单点能量与逐原子力 | $\epsilon_{\text{rel}}(U_{\text{pot}}) < 10^{-13}$；$\epsilon_{\text{abs},\max}(\mathbf{F}) < 10^{-12}\ \text{kJ/(mol}\cdot\text{nm)}$ |
| **解析力 vs 中心有限差分** | 对每个粒子的 $x, y, z$ 坐标施加步长 $h = 10^{-6}\ \text{nm}$ 的高精度（$\ge 65$ 位十进制）四阶 Richardson 外推中心差分 $R(h) = \frac{4D(h/2) - D(h)}{3}$（$D(h) = -\frac{U(r+h)-U(r-h)}{2h}$，使用 `Force-switch` 平滑势，且核查四点位于同一光滑分段与唯一最小镜像；保留原两点差分作为诊断输出；*2026-12-05 经项目负责人与异厂商独立审计签批，见 `docs/2026-12-05_M0_Audit_and_Closure.md`*） | 所有测试体系中，力分量最大相对误差 $\epsilon_{\text{rel}}(F_{i,\alpha}) < 10^{-8}$（阈值保持不变） |
| **解析维里 vs 仿射盒微扰差分** | 对盒矩阵施加应变 $\epsilon_{\alpha\beta} = \pm 10^{-6}$，计算 $\Xi_{\alpha\beta}^{\text{FD}} = \frac{U(+\epsilon) - U(-\epsilon)}{4\epsilon}$ 并与解析维里比对 | 6 个独立张量分量 $\Xi_{xx}, \Xi_{yy}, \Xi_{zz}, \Xi_{xy}, \Xi_{xz}, \Xi_{yz}$ 的相对误差均 $< 10^{-7}$ |
| **牛顿第三定律（内力守恒）** | 计算全体系所有原子受力矢量和 $\|\sum_{i=1}^N \mathbf{F}_i\|$ | $\|\sum_{i=1}^N \mathbf{F}_i\| < 10^{-11}\ \text{kJ/(mol}\cdot\text{nm)}$ |

### 2.3 L2 GROMACS 2026 同条件单点对标门禁（M0-G2）

测试体系：`S1_ORTHO_64` 与 `S3_TRICLINIC_512`（液态氩/甲烷粗粒化 LJ 体系，$r_c = 1.0\ \text{nm}$），分别在 `None`（Plain Cutoff）、`Potential-shift`、`Force-switch`（$r_1 = 0.8\ \text{nm}$）三种截断模式下与 GROMACS 2026（双精度 `gmx_d` 或单点提取）对比。

| 验收项 | 量化通过标准 |
| :--- | :--- |
| **总势能误差** | $\epsilon_{\text{rel}}(U_{\text{pot}}) < 10^{-6}$ |
| **逐原子受力误差** | $\text{RMSD}(\mathbf{F}) < 10^{-6}\ \text{kJ/(mol}\cdot\text{nm)}$ 且 $\epsilon_{\text{abs},\max}(\mathbf{F}) < 10^{-5}\ \text{kJ/(mol}\cdot\text{nm)}$ |
| **瞬时压强与维里张量误差** | 静力维里分量相对误差 $\epsilon_{\text{rel}}(\Xi_{\alpha\beta}) < 10^{-5}$ |

### 2.4 L3 NVE 积分器阶数与能量守恒门禁（M0-G3）

测试体系：`S3_TRICLINIC_512`（平衡态密闭 LJ 流体，$T \approx 100\ \text{K}$，使用 `Force-switch` 势消除截断不连续噪声）。

| 验收项 | 测试方法 | 量化通过标准 |
| :--- | :--- | :--- |
| **二阶辛收敛阶验证** | 分别以步长 $\Delta t \in \{2.0, 1.0, 0.5\}\ \text{fs}$ 运行 $10\ \text{ps}$ NVE，拟合总能量标准差 $\sigma_E(\Delta t) \propto \Delta t^p$ | 拟合收敛阶 $p \in [1.90, 2.10]$（步长减半，能量波动降至约 $1/4$） |
| **长时 NVE 能量漂移** | 以 $\Delta t = 1.0\ \text{fs}$ 连续运行 $100,000$ 步（$100\ \text{ps}$），线性回归计算总能量斜率 $\frac{dE_{\text{tot}}}{dt}$ | 归一化漂移率 $\frac{|dE_{\text{tot}}/dt|}{N_{\text{dof}} k_B T} < 10^{-5}\ \text{ps}^{-1}$ |
| **质心总动量守恒** | 初始去除质心平动后运行 $100\ \text{ps}$ NVE | 末态总动量模长 $\|\sum m_i \mathbf{v}_i\| < 10^{-10}\ \text{amu}\cdot\text{nm/ps}$ |

---

## 3. M1 阶段验收标准（CUDA 分簇加速、混合精度与硬件性能）

M1 交付物包含 `dynamol-cuda` 后端、分簇空间邻居表、`f32` 计算 + `int64` 定点累加内核、GPU 驻留积分循环及溢出熔断机制。

### 3.1 L1/L2 GPU vs CPU(`f64`) 数值精度门禁（M1-G1）

测试体系：`S4_GPU_10K`（10,000 粒子）与 `S5_GPU_100K`（100,000 粒子），在 `--deterministic` 模式下与 `dynamol-cpu` (`f64`) 比对。

| 验收项 | 量化通过标准 |
| :--- | :--- |
| **单点总势能相对误差** | $\epsilon_{\text{rel}}(U_{\text{pot}}) < 10^{-5}$ |
| **单点逐原子力误差** | $\text{RMSD}(\mathbf{F}) < 10^{-4}\ \text{kJ/(mol}\cdot\text{nm)}$ 且 $\epsilon_{\text{abs},\max}(\mathbf{F}) < 10^{-3}\ \text{kJ/(mol}\cdot\text{nm)}$ |
| **单点维里张量误差** | 主对角维里分量相对误差 $\epsilon_{\text{rel}}(\Xi_{\alpha\alpha}) < 10^{-4}$ |
| **位级确定性复现（Deterministic Mode）** | 同一构型在 `--deterministic` 模式下独立运行 3 次（每次 5,000 步），末态坐标、速度与能量字节完全一致（`SHA-256` 哈希相同） |

### 3.2 混合精度硬件安全熔断门禁（M1-G2）

| 验收项 | 测试方法 | 量化通过标准 |
| :--- | :--- | :--- |
| **`int64` 溢出主动拦截** | 在 `S4_GPU_10K` 中人为植入一对间距 $r_{ij} = 0.04\ \text{nm}$ 的极度重叠粒子，运行单步力计算 | 引擎在当前步立即捕获 `ERR_FORCE_OVERFLOW`，返回明确错误码与涉事原子索引，**严禁发生无提示回绕或生成 `NaN` 轨迹** |
| **软核最小化脱险能力** | 对上述重叠体系运行软核能量最小化（Soft-Core EM）后再切换标准动力学 | 最大原子力在 500 步内降至 $< 10^3\ \text{kJ/(mol}\cdot\text{nm)}$，随后正常 NVE 稳定运行 |

### 3.3 L3 GPU 长时稳定性与统计力学等价门禁（M1-G3）

测试体系：`S5_GPU_100K`（100,000 粒子液态 LJ 体系，$r_c = 1.2\ \text{nm}$，$\Delta t = 2.0\ \text{fs}$）。

| 验收项 | 测试方法 | 量化通过标准 |
| :--- | :--- | :--- |
| **百万步长时 NVE 稳定性** | 在 RTX 5060 Ti 上连续运行 $1,000,000$ 步（$2.0\ \text{ns}$） | 全程零 `NaN`/`Inf`；归一化总能量漂移率 $< 5 \times 10^{-5}\ \text{ns}^{-1}$ |
| **径向分布函数 $g(r)$ 对标** | 对比 DynaMol GPU 与 GROMACS 2026 在同温同密度下的平衡态 $g(r)$（$r \in [0.25, 1.20]\ \text{nm}$，步长 $0.005\ \text{nm}$） | 离散 $L_2$ 范数偏差 $\sqrt{\frac{1}{M}\sum_{k=1}^M (g(r_k) - g^{\text{GMX}}(r_k))^2} < 0.01$ |

### 3.4 L4 RTX 5060 Ti（8151 MiB）性能与显存门禁（M1-G4）

| 验收项 | 测试方法 | 量化通过标准 |
| :--- | :--- | :--- |
| **分簇尺寸实测选型** | 在 RTX 5060 Ti 上对 $4\times 4$、$8\times 4$、$8\times 8$ 三种分簇规格执行同条件基准测试并提交性能报告 | 选定最优分簇参数并固化为默认配置（附 Nsight Compute 访存与 SM 利用率截图/日志） |
| **单卡极限吞吐对标** | `S5_GPU_100K`（100,000 粒子，$r_c = 1.2\ \text{nm}$，$\Delta t = 2.0\ \text{fs}$，每 20 步更新邻居表）与同机 GROMACS 2026 同条件实测 | `--fast` 模式下吞吐量 $\ge 85\%$ GROMACS 2026 实测值 |
| **峰值显存控制** | 监控 100,000 粒子运行全周期 GPU 显存峰值 | 峰值显存占用 $< 1.5\ \text{GiB}$（为后续 M3/M4 扩展至 15.8 万原子复杂分子及 PME 留出 $> 6.5\ \text{GiB}$ 余量） |