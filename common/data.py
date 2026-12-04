"""数据加载、特征释义、缺失值检查与 Z-Score 标准化。

要点（报告里逐条对应）：
1. 糖尿病数据用 scaled=False 取原始量纲，标准化由本项目自己做（sklearn 默认
   scaled=True 返回的已经是“均值中心化 + 缩放”的数据，若再套一次 Z-score
   会把“自行标准化”这件事做重，也会掩盖特征的真实量纲）。
2. 波士顿房价数据在 sklearn 1.2 起因伦理原因被移出，这里从本地 CSV 读取
   （原始 506 条 / 13 特征 / medv 目标，与 load_boston 完全一致）。
3. Z-Score 的均值/标准差只在训练集上估计，再套用到测试集，避免数据泄漏。
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
BOSTON_CSV = DATA_DIR / "BostonHousing.csv"

DIABETES_FEATURES = {
    "age": "年龄 age（单位：岁，标准化后为无量纲）",
    "sex": "性别 sex（离散变量，标准化后为连续量）",
    "bmi": "体重指数 bmi（体重 kg / 身高 m²）",
    "bp": "平均动脉血压 bp（mmHg）",
    "s1": "总血清胆固醇 tc（mg/dl）",
    "s2": "低密度脂蛋白 ldl（mg/dl）",
    "s3": "高密度脂蛋白 hdl（mg/dl）",
    "s4": "总胆固醇 / HDL 比值 tch（无量纲）",
    "s5": "血清甘油三酯的对数值 ltg（对数尺度）",
    "s6": "血糖水平 glu（mg/dl）",
}
DIABETES_TARGET = "一年后疾病进展的定量指标（target，数值越大表示病情进展越严重）"

BOSTON_FEATURES = {
    "crim": "城镇人均犯罪率（per capita crime rate by town）",
    "zn": "住宅用地占比：单块面积 > 25000 平方英尺的地块占城镇住宅用地比例",
    "indus": "城镇非零售商业用地（工业/商业）面积比例",
    "chas": "是否临查尔斯河（虚拟变量：1 = 临河，0 = 不临河）",
    "nox": "一氧化氮浓度（每千万分比，pphm）",
    "rm": "每栋住宅的平均房间数",
    "age": "1940 年以前建成的自住房屋占比",
    "dis": "到波士顿 5 个就业中心的加权距离",
    "rad": "放射状公路可达性指数（1-24）",
    "tax": "每 $10,000 房产的全额财产税率",
    "ptratio": "城镇师生比（pupil-teacher ratio）",
    "b": "1000(Bk - 0.63)²，Bk 为城镇黑人居民比例（历史变量，敏感性来源）",
    "lstat": "低收入人群（lower status）占人口比例（%）",
}
BOSTON_TARGET = "medv：自住房屋中位数价格（千美元），目标变量"


class ZScoreScaler:
    """逐列 Z-Score 标准化：z = (x - mu) / sigma，mu/sigma 仅由训练集估计。"""

    def __init__(self):
        self.mu = None
        self.sigma = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mu = X.mean(axis=0)
        self.sigma = X.std(axis=0, ddof=0)
        self.sigma[self.sigma == 0] = 1.0  # 常数列保护，避免除零
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mu) / self.sigma

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        return np.asarray(Z, dtype=float) * self.sigma + self.mu


def load_diabetes_df():
    """返回 (DataFrame, 特征名列表, 目标名)。原始量纲，未标准化。"""
    d = load_diabetes(scaled=False, as_frame=True)
    df = d.frame.copy()
    cols = list(d.feature_names)
    return df[cols + ["target"]], cols, "target"


def load_boston_df():
    """返回 (DataFrame, 特征名列表, 目标名)。本地 CSV，506 行、13 特征。"""
    df = pd.read_csv(BOSTON_CSV)
    cols = [c for c in df.columns if c != "medv"]
    return df, cols, "medv"


def split_xy(df, feature_names, target="medv"):
    return df[feature_names].to_numpy(dtype=float), df[target].to_numpy(dtype=float)


def profile(df, feature_names, target):
    """数据集“体检”：规模、缺失值、类型、取值范围。"""
    missing = int(df.isna().sum().sum())
    rows = []
    for c in feature_names + [target]:
        s = df[c]
        rows.append({
            "column": c,
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "min": float(s.min()),
            "mean": float(s.mean()),
            "max": float(s.max()),
            "std": float(s.std()),
        })
    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "n_features": len(feature_names),
        "missing_total": missing,
        "duplicated_rows": int(df.duplicated().sum()),
        "columns": rows,
    }
