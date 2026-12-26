# UAV flight and rotatable-array cooperative control

无人机飞行与可旋转天线阵列协同控制的研究代码及主要实验结果。
核心实现为异构双 Actor SAC（代码类名 `MASAC`）；部分结果图使用 `DSAC` 作为方法标签。

## 代码入口

- `train_masac.py`：双 Actor、集中式 reward/cost critic 和拉格朗日约束训练；`--single-actor` 可运行单 Actor 对照。
- `train_csac_ac.py`：reward–cost switching 对照。
- `masac_model.py` / `masac_buffer.py`：策略、价值网络和经验回放。
- `env.py` / `utils.py` / `config.py`：环境、动力学、通感计算和配置。
- `sac_train_qc.py` / `sac_model1.py` / `buffer.py`：旧 SAC 基线。
- `plot_*.py` / `compare_dsac_ra_sac_model1.py` / `monte_carlo_masac.py`：绘图和评估。

## 运行

依赖见 `environment.yml`（历史环境导出，跨平台安装时可能需要调整构建版本）。

```bash
python train_masac.py --output MASAC_model
python train_masac.py --single-actor --output runs/new_single_actor
python plot_four_algorithms_convergence.py
python plot_four_algorithms_monte_carlo.py
python plot_four_algorithms_average_crb.py
```

训练和 checkpoint 评估需要安装相应 PyTorch、NumPy、SciPy、Matplotlib 和 tqdm 等依赖。
部分跨项目评估脚本依赖相邻的旧 `uav_ra_sac` 项目及其 checkpoint，使用前请检查命令行参数与路径。

## 主要结果

保留最新主实验 `runs/masac_csac_critic_1212_20261212_164944/`，以及 CSAC-A/B/C 对照的图表和轻量统计数据；原目录命名用于追溯实验。
历史运行结果不表示由当前源码重新生成，重绘与重新训练应区分。

### 四算法收敛

![Reward and cost](runs/four_algorithms_convergence/Four_Algorithms_Reward_Cost_Convergence.png)

### Monte Carlo 对比

![Monte Carlo](runs/four_algorithms_monte_carlo/Monte_Carlo_Combined_Tables.png)

![Average CRB](runs/four_algorithms_monte_carlo/Average_CRB.png)

### 主实验与基线对比

![Trajectories](runs/masac_csac_critic_1212_20261212_164944/comparison_with_ra_sac_model1/Two_Algorithm_MultiSpeed_3D_Trajectories.png)

![Key states](runs/masac_csac_critic_1212_20261212_164944/comparison_with_ra_sac_model1/Two_Algorithm_Key_State_Time_Series.png)

## 上传范围

包含主要源码、绘图脚本、精选 PNG/PDF/SVG、对应 CSV 与实验元数据。
不包含模型权重、优化器状态、经验回放、缓存及大型训练日志。
CRB 等指标的定义和单位需按评估脚本核对；图中标签不应直接当作物理标定或理论保证。
