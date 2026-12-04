"""任务三｜评估工程师：三个模型（LinearRegression / Ridge / Lasso）的 MSE 与 R²。

内容：
  1. 三个模型在训练集/测试集上的 MSE 与 R²（默认超参 + 交叉验证最优超参）
  2. Ridge / Lasso 是否缩小了“训练-测试”过拟合差距
  3. Lasso 系数条形图（CV 最优 alpha）
  4. 5 折交叉验证找最优 alpha
  5. alpha-R² 曲线

主数据集：波士顿房价；糖尿病数据集做同一套流程作为交叉验证。
产出：figures/*.png + results.json
运行：py task3_evaluation_engineer/run.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt

from common.data import load_boston_df, load_diabetes_df, split_xy
from common.style import AXIS, GRID, INK, INK2, MUTED, SERIES, apply_style, save, tidy

apply_style()
HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

ALPHAS = np.logspace(-3, 3, 61)
CV = KFold(n_splits=5, shuffle=True, random_state=42)
MODEL_COLOR = {"LinearRegression": SERIES[0], "Ridge": SERIES[1], "Lasso": SERIES[2]}


def mse(a, b):
    return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))


def r2(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(1 - np.sum((a - b) ** 2) / np.sum((a - a.mean()) ** 2))


def metrics(model, X_tr, y_tr, X_te, y_te):
    p_tr, p_te = model.predict(X_tr), model.predict(X_te)
    return {"train_mse": mse(y_tr, p_tr), "test_mse": mse(y_te, p_te),
            "train_r2": r2(y_tr, p_tr), "test_r2": r2(y_te, p_te),
            "gap_mse": mse(y_te, p_te) - mse(y_tr, p_tr),
            "gap_r2": r2(y_tr, p_tr) - r2(y_te, p_te)}


def cv_curve(estimator, X, y, param, alphas):
    """一维超参扫描：返回每个 alpha 的 5 折 CV 平均 R² 与标准差。"""
    gs = GridSearchCV(estimator, {param: alphas}, cv=CV,
                      scoring="neg_mean_squared_error", n_jobs=-1)
    gs.fit(X, y)
    res = gs.cv_results_
    means = -res["mean_test_score"]
    # 另算 R² 曲线（同一组 fold），用于画图
    r2_mean, r2_std = [], []
    for a in alphas:
        est = estimator.set_params(**{param: a})
        s = cross_val_score(est, X, y, cv=CV, scoring="r2")
        r2_mean.append(float(s.mean()))
        r2_std.append(float(s.std(ddof=1)))
    return gs, np.array(r2_mean), np.array(r2_std), means


# ------------------------------------------------------------------ 画图
def plot_metrics(rows, path, title):
    names = list(rows)
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.2))
    x = np.arange(len(names))
    w = 0.34

    ax = axes[0]
    ax.bar(x - w / 2, [rows[n]["train_mse"] for n in names], w,
           color=SERIES[0], label="训练集", edgecolor="#fcfcfb", linewidth=2)
    ax.bar(x + w / 2, [rows[n]["test_mse"] for n in names], w,
           color=SERIES[1], label="测试集", edgecolor="#fcfcfb", linewidth=2)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    tidy(ax, title="MSE：训练 vs 测试", ylabel="MSE（medv²，越小越好）", grid_axis="y")
    ax.set_ylim(0, max(max(rows[n]["train_mse"], rows[n]["test_mse"]) for n in names) * 1.32)
    ax.legend(loc="upper left", ncol=2)

    ax = axes[1]
    ax.bar(x - w / 2, [rows[n]["train_r2"] for n in names], w,
           color=SERIES[0], edgecolor="#fcfcfb", linewidth=2, label="训练集")
    ax.bar(x + w / 2, [rows[n]["test_r2"] for n in names], w,
           color=SERIES[1], edgecolor="#fcfcfb", linewidth=2, label="测试集")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    tidy(ax, title="R²：训练 vs 测试", ylabel="R²（越接近 1 越好）", grid_axis="y")
    ax.set_ylim(0, 1)

    ax = axes[2]
    gaps = [rows[n]["gap_mse"] for n in names]
    ax.barh(np.arange(len(names)), gaps,
            color=[MODEL_COLOR[n] for n in names], height=0.42,
            edgecolor="#fcfcfb", linewidth=2)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.axvline(0, color=AXIS, lw=1)
    for y, g in zip(np.arange(len(names)), gaps):
        ax.annotate(f"{g:+.3f}", (g, y), textcoords="offset points",
                    xytext=(6 if g >= 0 else -6, 0), ha="left" if g >= 0 else "right",
                    va="center", fontsize=9, color=INK2)
    tidy(ax, title="过拟合差距 = 测试 MSE − 训练 MSE", xlabel="medv²",
         grid_axis="x")
    lo, hi = min(min(gaps), 0), max(max(gaps), 0)
    ax.set_xlim(lo - 0.15, hi + 0.15)

    fig.suptitle(title, x=0.02, ha="left", fontsize=13, color=INK, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return save(fig, path)


def plot_coef(names, coefs, alpha, path):
    order = np.argsort(coefs)
    names_o = np.array(names)[order]
    coefs_o = np.array(coefs)[order]
    colors = [SERIES[0] if c >= 0 else SERIES[7] for c in coefs_o]
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    ax.barh(np.arange(len(names_o)), coefs_o, color=colors, height=0.62,
            edgecolor="#fcfcfb", linewidth=2)
    ax.set_yticks(np.arange(len(names_o)))
    ax.set_yticklabels(names_o, fontsize=9.5)
    ax.axvline(0, color=AXIS, lw=1)
    for y, c in zip(np.arange(len(names_o)), coefs_o):
        ax.annotate(f"{c:+.3f}", (c, y), textcoords="offset points",
                    xytext=(5 if c >= 0 else -5, 0), ha="left" if c >= 0 else "right",
                    va="center", fontsize=8.5, color=INK2)
    zero = [n for n, c in zip(names_o, coefs_o) if abs(c) < 1e-8]
    tidy(ax, title=f"Lasso 系数（CV 最优 alpha = {alpha:.3f}）",
         xlabel="标准化尺度下的系数（medv 每变化一个标准差）", grid_axis="x")
    if zero:
        ax.text(0.99, 0.02, "被压缩为 0 的特征：" + "、".join(zero),
                transform=ax.transAxes, ha="right", va="bottom",
                color=MUTED, fontsize=9)
    lim = max(np.abs(coefs_o).max(), 0.05)
    ax.set_xlim(-lim * 1.25, lim * 1.25)
    return save(fig, path)


def plot_alpha_curves(alpha, r2_ridge, sd_r2, r2_lasso, sd_l2, best_r, best_l,
                     path, title):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=True)
    for ax, (name, mean, sd, best, color) in zip(
            axes, [("Ridge", r2_ridge, sd_r2, best_r, SERIES[0]),
                   ("Lasso", r2_lasso, sd_l2, best_l, SERIES[2])]):
        ax.fill_between(alpha, mean - sd, mean + sd, color=color, alpha=0.12,
                        linewidth=0)
        ax.plot(alpha, mean, color=color, lw=2)
        ax.axvline(best, color=AXIS, lw=1)
        ax.annotate(f"最优 alpha = {best:.3f}\nCV R² = {mean[np.argmin(np.abs(alpha-best))]:.3f}",
                    (best, mean[np.argmin(np.abs(alpha - best))]),
                    textcoords="offset points", xytext=(8, -26),
                    color=INK2, fontsize=9)
        ax.set_xscale("log")
        ax.set_xlabel("正则化系数 alpha（对数轴）")
        tidy(ax, title=f"{name}：alpha–R² 曲线（5 折 CV）", grid_axis="both")
    axes[0].set_ylabel("交叉验证 R²（阴影为 ±1 标准差）")
    fig.suptitle(title, x=0.02, ha="left", fontsize=13, color=INK, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return save(fig, path)


def plot_pred(y_te, pred, name, path, title):
    """单模型散点：三个模型的预测几乎重合，分开画只会得到一团重叠的点。"""
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.scatter(y_te, pred, s=24, color=SERIES[0], alpha=0.7,
               edgecolors="#fcfcfb", linewidths=0.7)
    lo, hi = float(y_te.min()), float(y_te.max())
    ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1.2, zorder=1)
    ax.annotate("y = x（完美预测）", (hi, hi), textcoords="offset points",
                xytext=(-6, -14), ha="right", color=MUTED, fontsize=9)
    tidy(ax, title=title, xlabel="真实房价 medv（千美元）",
         ylabel="预测值（千美元）", grid_axis="both")
    return save(fig, path)


# ------------------------------------------------------------------ 主流程
def evaluate_dataset(df, feats, target, tag, label):
    X, y = split_xy(df, feats, target)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    sc = StandardScaler().fit(X_tr)
    Ztr, Zte = sc.transform(X_tr), sc.transform(X_te)

    pipe_r = Pipeline([("sc", StandardScaler()), ("m", Ridge())])
    pipe_l = Pipeline([("sc", StandardScaler()), ("m", Lasso(max_iter=200000))])

    gs_r, r2r, sdr, _ = cv_curve(pipe_r, X_tr, y_tr, "m__alpha", ALPHAS)
    gs_l, r2l, sdl, _ = cv_curve(pipe_l, X_tr, y_tr, "m__alpha", ALPHAS)
    best_r = float(gs_r.best_params_["m__alpha"])
    best_l = float(gs_l.best_params_["m__alpha"])

    models = {
        "LinearRegression": LinearRegression().fit(Ztr, y_tr),
        "Ridge": Ridge(alpha=best_r).fit(Ztr, y_tr),
        "Lasso": Lasso(alpha=best_l, max_iter=200000).fit(Ztr, y_tr),
    }
    rows = {k: metrics(m, Ztr, y_tr, Zte, y_te) for k, m in models.items()}

    # 默认超参（未调参）的对照，用来回答“调 alpha 到底有没有用”
    defaults = {"Ridge(alpha=1)": Ridge(alpha=1.0).fit(Ztr, y_tr),
                "Lasso(alpha=0.1)": Lasso(alpha=0.1, max_iter=200000).fit(Ztr, y_tr)}
    rows_default = {k: metrics(m, Ztr, y_tr, Zte, y_te) for k, m in defaults.items()}

    return {
        "n_train": len(y_tr), "n_test": len(y_te),
        "models": rows, "defaults": rows_default,
        "best_alpha": {"Ridge": best_r, "Lasso": best_l},
        "coefs": {k: m.coef_.tolist() for k, m in models.items()},
        "intercepts": {k: float(m.intercept_) for k, m in models.items()},
        "feature_names": feats,
        "cv_curve": {"alpha": ALPHAS.tolist(),
                     "ridge_r2": r2r.tolist(), "ridge_r2_sd": sdr.tolist(),
                     "lasso_r2": r2l.tolist(), "lasso_r2_sd": sdl.tolist()},
        "preds": {k: m.predict(Zte).tolist() for k, m in models.items()},
        "y_test": y_te.tolist(),
    }


def main():
    # ---------------- 波士顿 ----------------
    bdf, bf, bt = load_boston_df()
    box = evaluate_dataset(bdf, bf, bt, "boston", "波士顿房价")
    plot_metrics(box["models"], FIG / "fig3_1_boston_metrics.png",
                 "波士顿房价：三个模型在训练集 / 测试集上的 MSE 与 R²")
    plot_coef(bf, box["coefs"]["Lasso"], box["best_alpha"]["Lasso"],
              FIG / "fig3_2_lasso_coef.png")
    plot_alpha_curves(ALPHAS,
                      np.array(box["cv_curve"]["ridge_r2"]), np.array(box["cv_curve"]["ridge_r2_sd"]),
                      np.array(box["cv_curve"]["lasso_r2"]), np.array(box["cv_curve"]["lasso_r2_sd"]),
                      box["best_alpha"]["Ridge"], box["best_alpha"]["Lasso"],
                      FIG / "fig3_3_alpha_r2.png",
                      "波士顿房价：alpha–R² 曲线与交叉验证选参结果")
    plot_pred(np.array(box["y_test"]), np.array(box["preds"]["Lasso"]),
              "Lasso", FIG / "fig3_4_pred_vs_true.png",
              "测试集预测值 vs 真实值（Lasso，CV 最优 alpha）")

    # ---------------- 糖尿病 ----------------
    ddf, df_, dt = load_diabetes_df()
    dia = evaluate_dataset(ddf, df_, dt, "diabetes", "糖尿病")
    plot_metrics(dia["models"], FIG / "fig3_5_diabetes_metrics.png",
                 "糖尿病：三个模型在训练集 / 测试集上的 MSE 与 R²")
    plot_alpha_curves(ALPHAS,
                      np.array(dia["cv_curve"]["ridge_r2"]), np.array(dia["cv_curve"]["ridge_r2_sd"]),
                      np.array(dia["cv_curve"]["lasso_r2"]), np.array(dia["cv_curve"]["lasso_r2_sd"]),
                      dia["best_alpha"]["Ridge"], dia["best_alpha"]["Lasso"],
                      FIG / "fig3_6_diabetes_alpha_r2.png",
                      "糖尿病：alpha–R² 曲线与交叉验证选参结果")

    out = {"boston": box, "diabetes": dia}
    (HERE / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                       encoding="utf-8")

    # ---------------- 控制台 ----------------
    for key, res, unit in [("波士顿房价", box, "medv²"), ("糖尿病", dia, "target²")]:
        print("=" * 84)
        print(f"任务三｜评估工程师：{key}（训练 {res['n_train']} / 测试 {res['n_test']}）")
        print("=" * 84)
        print(f"{'模型':<18}{'train MSE':>10}{'test MSE':>10}{'train R²':>10}"
              f"{'test R²':>9}{'MSE差距':>9}{'R²差距':>8}")
        for name, r in res["models"].items():
            print(f"{name:<18}{r['train_mse']:>10.3f}{r['test_mse']:>10.3f}"
                  f"{r['train_r2']:>10.4f}{r['test_r2']:>9.4f}"
                  f"{r['gap_mse']:>9.3f}{r['gap_r2']:>8.4f}")
        print(f"  （CV 最优 alpha：Ridge={res['best_alpha']['Ridge']:.3f}, "
              f"Lasso={res['best_alpha']['Lasso']:.3f}）")
        print(f"{'默认超参对照':<18}{'':>10}{'':>10}{'':>10}{'':>9}{'MSE差距':>9}")
        for name, r in res["defaults"].items():
            print(f"{name:<18}{r['train_mse']:>10.3f}{r['test_mse']:>10.3f}"
                  f"{r['train_r2']:>10.4f}{r['test_r2']:>9.4f}"
                  f"{r['gap_mse']:>9.3f}")
        nz = int(np.sum(np.abs(np.array(res['coefs']['Lasso'])) > 1e-8))
        print(f"  Lasso 非零系数：{nz}/{len(bf if key=='波士顿房价' else df_)}")
        print()
    print(f"图表: {FIG}")


if __name__ == "__main__":
    main()
