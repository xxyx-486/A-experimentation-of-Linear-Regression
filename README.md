# 线性回归实验：五项任务实现

《机器学习》课程线性回归实验，按任务书拆成五个子任务：数据准备、梯度下降调参、模型评估与正则化、推导校对、完整建模程序。所有数值由脚本实际运行产出，结果分别落在各自目录的 `report.md` 与 `results.json` 中。

## 任务一览

| # | 角色 | 内容 | 目录 | 产出 |
| --- | --- | --- | --- | --- |
| 1 | 数据工程师 | 加载糖尿病与波士顿房价数据集，体检、特征释义、Z-Score 标准化 | `task1_data_engineer/` | 报告 + 6 图 + `results.json` |
| 2 | 算法工程师 | 三组学习率对比；批量 / 随机 / 小批量三种梯度下降对比 | `task2_algorithm_engineer/` | 报告 + 4 图 + `out.json`、`curves_A.json` |
| 3 | 评估工程师 | 三个模型（OLS / Ridge / Lasso）的测试 MSE 与 R²、Lasso 系数、alpha 调优 | `task3_evaluation_engineer/` | 报告 + 6 图 + `results.json` |
| 4 | AI 校对员 | 逐条校对 15 条推导陈述，给数值反例与修正版 | `task4_ai_proofreader/` | 待校对稿 + 校对报告 + `verification.json` |
| 5 | 完整程序 | 波士顿房价预测：从导入到结论的单文件程序，BGD 与 SGD 对比 | `task5_boston_full_program/` | 程序 + 报告 + 4 图 + `results.json` |

## 目录结构

```
linear_regression/
├── common/                       公共模块
│   ├── data.py                   数据集加载、特征释义、缺失检查、ZScoreScaler
│   ├── gd.py                     手写 LinearRegressionGD（批量/随机/小批量 + 学习率衰减 + 发散检测）
│   └── style.py                  统一配色、字体、图表样式
├── data/BostonHousing.csv        波士顿房价原始数据，506 × 13 特征 + medv
├── task1_data_engineer/
│   ├── run.py
│   ├── report.md
│   ├── results.json
│   └── figures/                  fig1_1 ~ fig1_4（分布、相关性、标准化前后）
├── task2_algorithm_engineer/
│   ├── run.py
│   ├── report.md
│   ├── out.json / curves_A.json
│   └── figures/                  fig2_1 ~ fig2_4（学习率曲线、边界、三方法对比）
├── task3_evaluation_engineer/
│   ├── run.py
│   ├── report.md
│   ├── results.json
│   └── figures/                  fig3_1 ~ fig3_6（指标、Lasso 系数、alpha–R²、预测散点）
├── task4_ai_proofreader/
│   ├── run.py                    13 项数值检查
│   ├── 推导稿_待校对.md            D1–D15
│   ├── 校对报告.md
│   └── verification.json
├── task5_boston_full_program/
│   ├── boston_price_prediction.py   单文件完整程序，9 个步骤
│   ├── report.md
│   ├── results.json
│   └── figures/                  fig5_1 ~ fig5_4（损失曲线、预测、残差、对比）
├── requirements.txt
└── run_all.ps1                   一键复现
```

## 环境与运行

Python 3.10+，依赖 numpy、pandas、matplotlib、scikit-learn、scipy。

```powershell
py -m pip install -r requirements.txt

# 逐项运行
py task1_data_engineer/run.py
py task2_algorithm_engineer/run.py
py task3_evaluation_engineer/run.py
py task4_ai_proofreader/run.py
py task5_boston_full_program/boston_price_prediction.py

# 或一键跑完五项
powershell -ExecutionPolicy Bypass -File run_all.ps1
```

`run_all.ps1` 会按顺序执行五个脚本，任一失败立即中止并报出脚本名。

> **本机环境注意**：这台机器的 Python 装在 `E:\python.exe`，`site` 模块把 `sys.prefix` 解析成 `E:`，导致 `E:\Lib\site-packages` 下的第三方包不在 `sys.path` 里。直接运行脚本前需设置 `$env:PYTHONPATH = "E:\Lib\site-packages"`，`run_all.ps1` 已代为设置。换机器或换虚拟环境时不需要这一步。

## 各任务要点

### 任务一：数据准备

- 糖尿病 442 × 10 特征，波士顿 506 × 13 特征；两者均 0 缺失值、0 重复行，无需插补。
- 糖尿病数据取 `load_diabetes(scaled=False)` 保留原始量纲，避免与后续 Z-Score 重复标准化。
- 波士顿数据用本地 CSV 而非 `load_boston()`：后者在 scikit-learn 1.2 因伦理争议被移除，CSV 与原版逐行一致。
- Z-Score 只在训练集上估计 μ、σ，再套用到测试集，防止泄漏。校验结果：各列均值最大偏离 4.7×10⁻¹⁵，标准差恰好 1.000。
- 分布上值得注意的两点：糖尿病 `target` 右偏（偏度 0.44），`s1` 与 `s2` 相关 0.90；波士顿 `crim` 严重右偏（5.22），`medv` 有 16 条正好等于 50.0——这是数据集在 50 千美元处的截断，也是后面高价房预测偏低的根源。

### 任务二：梯度下降与学习率

- 闭式解参照 J\* = 2868.55；稳定上界 `lr < 1/λmax(G) = 0.252`（G = (1/n)[X;1]ᵀ[X;1]）。
- 标准化后 lr = 0.001 / 0.01 / 0.1 全部收敛，分别用 973 / 96 / 8 轮到达最优附近，**lr=0.1 没有发散**。任务书预期的"先降后炸"在标准化数据上不成立，需要显式补两个实验：
  - 不标准化时，lr=0.001 也在第 7 轮溢出（0.01 第 5 轮、0.1 第 3 轮）；
  - 学习率扫描的实测首个发散点是 **0.26**，与理论上界 0.252 吻合，0.26 的曲线完整呈现先降后炸。
- 三种梯度下降在同一 300 轮下：BGD 测试 MSE 2887.5、0.01 s；SGD 2898.7 ± 15.0、0.70 s；MBGD（32）2889.0 ± 8.5、0.03 s。
- 读表时注意 epoch 不是公平计量：一个 epoch 内 BGD 更新 1 次、MBGD 11 次、SGD 353 次。按总耗时排序是 BGD ≪ MBGD ≪ SGD，小批量是精度与耗时的折中点；固定学习率的 SGD 存在噪声底，必须配衰减才能贴到最优。

### 任务三：模型评估与正则化

| 模型 | 波士顿 测试 MSE / R² | 过拟合差距 | 糖尿病 测试 MSE / R² | 过拟合差距 |
| --- | --- | --- | --- | --- |
| OLS | 24.291 / 0.6688 | 2.650 | 2900.19 / 0.4526 | 31.644 |
| Ridge | 24.377 / 0.6676 | 2.717 | 2893.25 / 0.4539 | 23.482 |
| Lasso | 24.297 / 0.6687 | 2.655 | 2881.74 / 0.4561 | 7.339 |

- 波士顿上三个模型几乎重合（测试 MSE 极差 0.35%），正则化没有缩小差距——样本特征比 31:1，本来不过拟合，CV 给 Lasso 选的 α=0.0016 几乎等于 OLS，13 个系数全非零。
- 糖尿病上差距从 31.6 压到 23.5（Ridge）、7.3（Lasso）。原因是 `s1`/`s2`/`s4` 共线严重，Lasso 把 `s3` 的系数压成 0，剔除了冗余维度；Ridge 只整体缩小，改善有限。
- 反例同样重要：Lasso 用默认 α=0.1 时测试 MSE 涨到 25.66、差距扩大到 3.51，正则化过强就是欠拟合，α 必须交叉验证选。
- alpha–R² 曲线给出的实用判据：进入平台区后不再往右调；α>10 时 Lasso 把所有系数压零，R² 跌破 0。
- Lasso 系数（标准化尺度）：`lstat` −3.61、`dis` −3.07、`ptratio` −2.04、`nox` −2.01；`rm` +3.15、`rad` +2.22、`b` +1.13，方向与相关性分析一致。

### 任务四：推导校对

15 条陈述判定为 **4 条正确、2 条部分正确、9 条错误**，每条都有 `verification.json` 中的数值证据（C1–C13），判定由脚本按阈值给出，换机器结论不变。典型错误：

- **梯度多乘了 2**：J=½Σr² 对应 Xᵀ(Xw−y)，稿中写成 2Xᵀ(Xw−y)，与有限差分相对误差恰为 1.00，逐元素比值中位数 2.000。
- **"XᵀX 一定可逆"**：复制一列后 cond=8.7×10¹⁶，inv 解与 lstsq 解的系数差 0.919；可逆的充要条件是 X 列满秩，否则用伪逆或加正则。
- **特征中心化后截距为 0**：错，b=ȳ=3.110（标签未中心化），强行置 0 使 MSE 增加 9.674。
- **Lasso 有 Ridge 同形闭式解**：错，L1 在 0 点不可导，只能用 KKT 条件刻画；硬套 Ridge 公式时非零系数处 ||g|−λ|=0.391，严重违背次梯度条件。
- **系数还原漏截距**：w_raw=w_z/s 成立，但 b_raw=b_z−Σw_z·μ/s，稿中直接写 b_raw=b_z。
- **R² 分母用训练集方差**：错，SSE 与 SST 必须同源，按稿中公式算得 0.7204，实际 0.6688。
- **用测试集选 α 再报同一测试集 R²**：乐观偏差 +0.0340（0.7026 vs 0.6685）。

报告第 3 节给出可直接替换原稿的修正版推导，统一采用 J=(1/n)‖Xw+b−y‖²、梯度 (2/n)Xᵀr。

### 任务五：完整程序

单文件 `boston_price_prediction.py`，9 个带注释的步骤：导入、指标、绘图、读取体检、划分、标准化、稳定性上界、BGD、SGD（5 折 CV 选 lr 与衰减）、评估、可视化、结论。

| 模型 | 测试 MSE | 测试 R² | 参数更新次数 | 耗时 |
| --- | --- | --- | --- | --- |
| BGD（lr=0.0995，600 轮） | 24.292 | 0.6688 | 600 | 0.01 s |
| SGD（lr=0.003，decay=0.2，600 轮） | 24.314 | 0.6685 | 242,400 | ≈1.6 s |
| 闭式解 OLS（参照） | 24.291 | 0.6688 | — | — |

- 学习率不靠试错：先算 λmax=6.028，上界 0.166，取 60% 即 0.0995。
- SGD 必须衰减：固定 lr=0.01 时测试 MSE 停在 41.61，加 `lr/(1+decay·t)` 后才回到 24.31。
- 残差均值 +0.24、标准差 4.92，同方差假设基本成立；预测值在 35–43 区间的残差几乎全为正，对应 `medv` 在 50 处截断导致的系统性低估。
- 本数据规模下 SGD 比 BGD 慢约两个数量级，它的优势要等样本量到百万级或内存放不下全量数据时才会体现。

## 公共模块

- `common/data.py`：数据集加载与特征释义、缺失值与重复行检查、`ZScoreScaler`（含 σ=0 的常数列保护）。
- `common/gd.py`：`LinearRegressionGD` 支持 `batch_size=None/1/32` 三种模式、`lr_decay` 学习率衰减、逐轮损失记录与溢出检测（`diverged_at`）。
- `common/style.py`：固定 8 色分类色序（按系列身份而非大小排序）、单色相顺序色阶、蓝–灰–红发散色阶用于相关矩阵；中文字体统一 Microsoft YaHei 并关闭负号乱码。

## 数据说明

- 波士顿房价数据（Harrison & Rubinfeld, 1978）已随仓库提供 `data/BostonHousing.csv`，不依赖网络下载，也不受 scikit-learn 版本变动影响。
- 糖尿病数据来自 `sklearn.datasets.load_diabetes()`，标签 `target` 是基线后一年疾病进展的定量指标，越大表示病情越重。
- 波士顿 `medv` 在 50 处右截断（16 条样本恰为 50.0），模型对高价房的预测会被系统性压低，评估时应结合这一点解读残差与 R² 上限。

## 结果速览

| 任务 | 结论 |
| --- | --- |
| 1 | 两数据集 0 缺失 0 重复；Z-Score 后均值 ≈0、标准差 =1；共线与截断两处数据特性影响后续所有结论 |
| 2 | 标准化后 lr 只影响速度（973/96/8 轮）；真正边界是 lr<0.252，实测 0.26 发散；BGD 最省时，SGD 需衰减，MBGD 折中 |
| 3 | 波士顿三模型 R²≈0.669、正则化无效；糖尿病差距 31.6→7.3，Lasso 有效；α 必须 CV 选 |
| 4 | 15 条中 9 错 2 部分对；错误集中在损失-梯度不自洽、秩条件、Lasso 解形式、截距还原与数据泄漏 |
| 5 | BGD 与 SGD 精度等价（R² 0.6688 / 0.6685），代价差约 130 倍；BGD 与闭式解 MSE 只差 0.0005 |
