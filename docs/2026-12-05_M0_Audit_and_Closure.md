# M0 异厂商独立物理审计报告与结案记录（FL-002 / FL-003）

- **审计日期**：2026-12-05
- **被审计实现方（Implementer）**：OpenAI Codex（`candidate/m0` `1b1637a`）
- **独立物理审计官（Auditor，异厂商）**：Google Antigravity / Gemini
- **项目负责人签批**：已获项目负责人授权（2026-12-05）

---

## 1. FL-003 独立审计结论（`RESOLVED`）

### 1.1 数学公式与量纲核验
检查 `crates/dynamol-oracle/src/lib.rs` 第 62–72 行：
- $q = (\sigma^2 / r^2)^3 = (\sigma/r)^6$（无量纲）。
- `attraction` $= 4\varepsilon q$（$\text{kJ/mol}$）。
- 基础 LJ 力因子：
  $$-\frac{1}{r}\frac{dV_{\text{LJ}}}{dr} = \frac{24\varepsilon q(2q - 1)}{r^2} = \frac{6 \cdot \text{attraction} \cdot (2q - 1)}{r^2}\quad [\text{kJ/(mol}\cdot\text{nm}^2)]$$
- 符号核验：当 $r < 2^{1/6}\sigma$ 时 $2q > 1 \Rightarrow \text{factor} > 0$，粒子 $i$ 受力沿 $\mathbf{d} = \mathbf{r}_i - \mathbf{r}_j$ 方向（排斥）。当 $r = \sigma$ 时 $q=1$，$|\mathbf{F}| = 24\varepsilon/\sigma\ [\text{kJ/(mol}\cdot\text{nm})]$。
- Force-switch 附加径向项 `(c12 * f12 - c6 * f6) / r` 与 `PHYSICS_SPEC.md` §3.2 完全一致。

### 1.2 算法独立性核验
- `dynamol-oracle` 采用纯 $O(N^2)$ 双循环 + 三斜回代最小镜像 `candidate()` + 独立分幂 `power_term(6/12)`，不含空间网格与邻居表。
- `dynamol-cpu` 采用分数空间 `Grid` 27 邻域单元表 + 27 镜像遍历 `image()` + 合并多项式 `Potential` + Neumaier 补偿势能求和。
- 两条路径零共享搜索与求力代码，满足 `AGENTS.md` 第四条独立性要求。

### 1.3 数值与永久回归
- `verification/fixtures/repulsive_pair.lj` 永久回归 `fl003_repulsive_pair_matches_independent_backend` 差异为 `0.0`。
- `S2_TRICLINIC_256` 全体系最大绝对力差为 `4.66294e-15 kJ/(mol·nm)`，远低于冻结门槛 `1e-12`。
- **裁定**：`FL-003` 物理、数学、独立性与回归全部达标，状态更新为 `RESOLVED`。

---

## 2. FL-002 独立审计结论（`RESOLVED`）

### 2.1 原两点公式截断与舍入根因
- 中心两点差分 $D(h) = -\frac{U(x+h)-U(x-h)}{2h} = F(x) - \frac{h^2}{6} U'''(x) - \frac{h^4}{120} U^{(5)}(x) + \cdots$。
- 在 `S2_TRICLINIC_256` 近距强排斥对（$r \approx 0.245\ \text{nm}$）下，$U''' \propto r^{-15}$ 导致 65/85 位精确算术中第 227 号原子 $y$ 分量相对截断误差恒为 `1.9658192664e-8 > 1e-8`，属于测试差分格式本身的 $O(h^2)$ 截断误差；原生 `f64` 总势能相减进一步叠加约 $10^{-6}$ 的有效位量化噪声。

### 2.2 四阶 Richardson 外推参考方法核验
- 采用 $R(h) = \frac{4 D(h/2) - D(h)}{3}$ 在 65 位精度下对精确提升的 binary64 坐标求值，保持 $h = 10^{-6}\ \text{nm}$ 与冻结容差 `1e-8` **不变**。
- Taylor 展开消去 $O(h^2)$ 项，主余项为 $\frac{h^4}{480}U^{(5)}(x)$（保守五阶界系数 $(4/1920 + 1/120)/3 = 1/288$）。
- 光滑性前提核验：Force-switch 在 $r_1$ 与 $r_c$ 处势能为 $C^2$（力为 $C^1$，力的二阶导有跳量），因此差分前显式核查全部四个采样点 $\{x\pm h, x\pm h/2\}$ 位于同一光滑分段且最小镜像唯一。
- 全量 966 个力分量实测最大相对误差：CPU `6.39e-12`、Oracle `1.27e-11`，均小于 `1e-8` 超过 3 个数量级；原有两点诊断输出保留。
- **裁定**：经负责人签批与异厂商数学审计确认，`FL-002` 状态更新为 `RESOLVED`，**M0 阶段正式结案**。
