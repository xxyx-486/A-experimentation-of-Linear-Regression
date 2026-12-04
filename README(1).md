# 线性回归实验｜五项任务实现

依据 `E:\李\线性回归实验任务书.doc` 完成，对应平台上的五个任务条目：

| # | 平台任务 | 目录 | 交付物 |
|---|----------|------|--------|
| 1 | 数据工程师：加载糖尿病数据集、波士顿房价数据集 | `task1_data_engineer/` | 报告 + 6 张图 + `results.json` |
| 2 | 算法工程师：三组不同学习率的对比及课后三种不同梯度的对比 | `task2_algorithm_engineer/` | 报告 + 4 张图 + `out.json` |
| 3 | 评估工程师：评估三个模型测试集上的 MSE 和 R² | `task3_evaluation_engineer/` | 报告 + 6 张图 + `results.json` |
| 4 | AI 校对推导过程是否有错误——AI 校对员 | `task4_ai_proofreader/` | 待校对稿 + 校对报告 + 数值校验脚本 |
| 5 | 线性回归模型——波士顿房价预测（完整程序） | `task5_boston_full_program/` | 完整程序 + 报告 + 4 张图 |

## 目录结构

```
linear_regression/
├── common/                 公共模块：数据加载、Z-Score、梯度下降、绘图样式
│   ├── data.py             数据集、特征释义、缺失值检查、ZScoreScaler
│   ├── gd.py               手写批量/随机/小批量梯度下降
│   └── style.py            统一配色与字体（色盲安全的固定色序）
├── data/BostonHousing.csv  波士顿房价原始数据（506 × 13 特征 + medv）
├── task1_data_engineer/
├── task2_algorithm_engineer/
├── task3_evaluation_engineer/
├── task4_ai_proofreader/
├── task5_boston_full_program/
├── requirements.txt
└── run_all.ps1             一键复现全部结果
```

## 运行

```powershell
py -m pip install -r requirements.txt
# 逐项运行
py task1_data_engineer/run.py
py task2_algorithm_engineer/run.py
py task3_evaluation_engineer/run.py
py task4_ai_proofreader/run.py
py task5_boston_full_program/boston_price_prediction.py
# 或一键运行
powershell -ExecutionPolicy Bypass -File run_all.ps1
```

> **本机环境注意**：这台机器的 Python 安装在 `E:\python.exe`，`site` 模块把
> `sys.prefix` 解析成了 `E:`，导致标准库之外的包（numpy、scikit-learn 等）
> 虽然装在 `E:\Lib\site-packages` 却不在 `sys.path` 里。直接运行上面的脚本
> 前需要先执行 `$env:PYTHONPATH = "E:\Lib\site-packages"`；`run_all.ps1`
> 已经替你设好了。换到别的机器时无需这一步。

## 关键结果速览

| 任务 | 结论 |
|------|------|
| 1 | 糖尿病 442×10、波士顿 506×13，两者均 **0 缺失值、0 重复行**；Z-Score 后各列均值 ≈ 0（最大 4.7×10⁻¹⁵）、标准差 = 1.000 |
| 2 | 标准化后 lr = 0.001 / 0.01 / 0.1 均在 **973 / 96 / 8** 轮内收敛到最优附近，且 lr=0.1 **没有发散**；真正的发散边界是 `lr < 1/λmax(G) ≈ 0.252`，实测首个发散点是 0.26 |
| 2 | 批量 / 随机 / 小批量三种梯度下降在同一 300 轮下测试 MSE 2887.5 / 2898.7 / 2889.0，耗时 0.01 s / 0.70 s / 0.03 s |
| 3 | 波士顿：三个模型测试 R² 均 ≈ 0.669，训练-测试 MSE 差距 2.65 → 2.72 → 2.66，**正则化几乎没缩小差距**（本来就不过拟合）；糖尿病：差距 31.6 → 23.5 → **7.3**，Lasso 明显抑制过拟合 |
| 4 | 15 条待校对陈述：**4 条正确、2 条部分正确、9 条错误**，每条给出可复现的数值反例 |
| 5 | BGD 测试 MSE 24.29 / R² 0.669，SGD 24.31 / 0.668——**精度相当，SGD 耗时约为 BGD 的 130 倍** |

## 图表约定

- 分类配色为固定顺序的 8 色（按系列身份固定，不按大小重排），顺序色阶只用一个蓝色相，
  相关性矩阵用蓝–灰–红的发散色阶。
- 中文标注统一使用 Microsoft YaHei，`axes.unicode_minus` 关闭负号乱码。
- 每张图都在对应目录的 `figures/` 下，报告里按相对路径引用。
