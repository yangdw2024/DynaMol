# 键合单点候选

从已配置 D/E 构建环境的工作树执行以下命令。输出 JSON 包含四个键合分项、分项和合成后的力与内部维里，坐标与能量单位沿用仓库契约。输出的 scope 为 bonded_only_candidate。

```powershell
& ./.cache/cargo_target/release/dynamol.exe bonded-point --gro verification/fixtures/bonded/mixed/aba/frame.gro --top verification/fixtures/bonded/mixed/aba/system.top
```

谐键和谐角取 $U=k(x-x_0)^2/2$，角度及相位在分子模板展开前从度转为弧度。周期 proper/9 和 improper/4 按各自原子顺序逐行累加 $U=k[1+cos(nphi-phi_s)]$。对于按原子顺序向前的连线 $b_1,b_2,b_3$，令 $n_1=b_1	imes b_2,n_2=b_2	imes b_3$，有
$phi=mathrm{atan2}((n_1	imes n_2)cdot b_2/|b_2|,n_1cdot n_2)$。实现对这些向量运算解析求导，得到每条连线梯度 $g_l=partial U/partial b_l$。连线起点受力加 $g_l$，终点减 $g_l$，内部维里按 $rac12sum_l b_lotimes g_l$ 累加。[公开函数与单位定义](https://manual.gromacs.org/documentation/2026.3/reference-manual/functions/bonded-interactions.html)

候选对有限、非退化局部几何求值。使用现有 CPU 周期镜像搜索，并要求每条镜像连线严格短于规约盒最小对角半长。超出该范围返回诊断。非零刚度项遇零长度连线或共线角、共线二面角时返回源文件行、分子实例及原子号。零刚度项返回零，周期数为零时返回常数势。后两项仍参与拓扑声明，退化点处理将随物理规范审阅。

命令加载完整分子拓扑，输出明确限定为键合贡献。完整分子单点还需合并多类型短程非键合及特殊对，带电和约束动力学沿既定路线验证。候选实现及本轮数值对照处于待独立签审状态。

以下两条命令分别复跑 GROMACS 归档对照，以及独立 75 位标量势的坐标和应变微分。第二条使用已安装的 mpmath。输入散列与原始外部报告绑定在 fixtures/bonded/reference.json。

```text
python -B verification/verify_bonded.py --binary .cache/cargo_target/release/dynamol.exe
python -B verification/verify_bonded_reference.py --binary .cache/cargo_target/release/dynamol.exe
```

当前固定的 25 个构型覆盖正交盒、倾斜盒、跨面、镜像、多项周期势和重复分子段。GROMACS 输出的分项势、3N 力与九个维里逐值比较。独立参考从原始十进制坐标重建势能，以完整的最近晶格点搜索选择局部镜像分支，并在该分支上微分。两套候选检查沿用先前外部参考实验的 $10^{-9}$ 绝对误差预算，现行 M0/M1 的冻结裁决继续单独执行。
