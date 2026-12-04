"""任务五｜线性回归模型——波士顿房价预测（完整程序）。

这是一份可直接运行的完整实现：导入 → 读取 → 探查 → 划分 → 标准化 →
安装两个手写求解器（批量梯度下降 BGD / 随机梯度下降 SGD）→ 训练 → 评估 →
可视化 → 对比。

用法：
    py boston_price_prediction.py

输出：
    figures/fig5_1_bgd_sgd_curves.png   两个优化器的损失曲线
    figures/fig5_2_predictions.png      预测值 vs 真实值
    figures/fig5_3_residuals.png        残差诊断
    figures/fig5_4_comparison.png       性能对比
    results.json                        全部指标
"""
# ---------------------------------------------------------------- 1 导入
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

import matplotlib.pyplot as plt

from common.data import (BOSTON_FEATURES, BOSTON_TARGET, ZScoreScaler,
                         load_boston_df, split_xy)
from common.gd import LinearRegressionGD
from common.style import AXIS, INK, INK2, MUTED, SERIES, apply_style, save, tidy

apply_style()
HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)


# ---------------------------------------------------------------- 2 评估指标
def metrics(y_true, y_pred):
    err = np.asarray(y_true) - np.asarray(y_pred)
    sse = float(np.sum(err ** 2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return {
        "mse": float(np.mean(err ** 2)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - sse / sst),
    }


def smooth(h, k):
    h = np.asarray(h, dtype=float)
    k = max(1, int(k))
    if k == 1 or len(h) < k:
        return h
    pad = np.concatenate([np.full(k - 1, h[0]), h, np.full(k - 1, h[-1])])
    return np.convolve(pad, np.ones(k) / k, mode="valid")[: len(h)]


# ---------------------------------------------------------------- 3 绘图
def plot_curves(hist_b, hist_s, j_star, path):
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    for i, (name, h) in enumerate([("批量梯度下降 BGD", hist_b), ("随机梯度下降 SGD", hist_s)]):
        ax.plot(np.arange(len(h)), h, color=SERIES[i], lw=0.9, alpha=0.28)
        ax.plot(np.arange(len(h)), smooth(h, max(3, len(h) // 60)),
                color=SERIES[i], lw=2, label=name)
    ax.axhline(j_star, color=AXIS, lw=1)
    ax.annotate(f"闭式解最优 MSE = {j_star:.2f}", (len(hist_b) * 0.6, j_star),
                textcoords="offset points", xytext=(0, 12), ha="center",
                color=MUTED, fontsize=9)
    # 损失从约 45 收敛到 21.6，跨度不到一个数量级，线性纵轴反而比对数轴更能看清下降过程
    ax.set_ylim(j_star * 0.98, max(hist_b[0], hist_s[0]) * 1.12)
    ax.annotate(f"起点 {hist_b[0]:.1f}", (0, hist_b[0]), textcoords="offset points",
                xytext=(6, -4), color=INK2, fontsize=9)
    tidy(ax, title="训练损失随 epoch 的变化（细线为原始值，粗线为平滑值）",
         xlabel="epoch", ylabel="训练集 MSE", grid_axis="y")
    ax.legend(loc="upper right")
    return save(fig, path)


def plot_predictions(y_te, pred_b, pred_s, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.4), sharex=True, sharey=True)
    lo, hi = float(min(y_te.min(), pred_b.min(), pred_s.min())), float(max(y_te.max(), pred_b.max(), pred_s.max()))
    for i, (ax, name, p) in enumerate(zip(axes, ["批量梯度下降 BGD", "随机梯度下降 SGD"],
                                          [pred_b, pred_s])):
        ax.scatter(y_te, p, s=22, color=SERIES[i], alpha=0.65,
                   edgecolors="#fcfcfb", linewidths=0.6)
        ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1.2, zorder=1)
        r2 = 1 - np.sum((y_te - p) ** 2) / np.sum((y_te - y_te.mean()) ** 2)
        ax.annotate(f"R² = {r2:.3f}", (0.05, 0.92), xycoords="axes fraction",
                    color=INK2, fontsize=10)
        tidy(ax, title=name, xlabel="真实房价（千美元）",
             ylabel="预测值（千美元）", grid_axis="both")
    fig.suptitle("测试集：两个模型的预测几乎重合，都紧贴 y = x",
                 x=0.02, ha="left", fontsize=12.5, color=INK, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return save(fig, path)


def plot_residuals(y_te, pred_b, pred_s, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), sharey=True)
    for i, (ax, name, p) in enumerate(zip(axes, ["批量梯度下降 BGD", "随机梯度下降 SGD"],
                                          [pred_b, pred_s])):
        r = np.asarray(y_te) - np.asarray(p)
        ax.scatter(p, r, s=22, color=SERIES[i], alpha=0.65,
                   edgecolors="#fcfcfb", linewidths=0.6)
        ax.axhline(0, color=AXIS, lw=1.2)
        ax.annotate(f"残差均值 {r.mean():+.2f}，标准差 {r.std():.2f}",
                    (0.05, 0.92), xycoords="axes fraction", color=INK2, fontsize=9)
        tidy(ax, title=name, xlabel="预测值（千美元）",
             ylabel="残差（真实 − 预测）", grid_axis="both")
    fig.suptitle("残差诊断：围绕 0 分布、无明显喇叭口，说明线性假设基本成立",
                 x=0.02, ha="left", fontsize=12.5, color=INK, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return save(fig, path)


def plot_comparison(res, path):
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.8))
    names = ["BGD", "SGD"]
    colors = [SERIES[0], SERIES[1]]

    ax = axes[0]
    vals = [res["BGD"]["test"]["mse"], res["SGD"]["test"]["mse"]]
    ax.bar(names, vals, color=colors, width=0.5, edgecolor="#fcfcfb", linewidth=2)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.2f}", (i, v), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=9.5, color=INK2)
    tidy(ax, title="测试集 MSE（越低越好）", ylabel="medv²", grid_axis="y")
    ax.set_ylim(0, max(vals) * 1.2)

    ax = axes[1]
    vals = [res["BGD"]["test"]["r2"], res["SGD"]["test"]["r2"]]
    ax.bar(names, vals, color=colors, width=0.5, edgecolor="#fcfcfb", linewidth=2)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=9.5, color=INK2)
    tidy(ax, title="测试集 R²（越高越好）", ylabel="R²", grid_axis="y")
    ax.set_ylim(0, 1)

    ax = axes[2]
    vals = [res["BGD"]["time"], res["SGD"]["time"]]
    ax.bar(names, vals, color=colors, width=0.5, edgecolor="#fcfcfb", linewidth=2)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.2f}s", (i, v), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=9.5, color=INK2)
    tidy(ax, title="训练耗时", ylabel="秒", grid_axis="y")
    ax.set_ylim(0, max(vals) * 1.2)

    fig.suptitle("BGD vs SGD：精度接近，代价不同", x=0.02, ha="left",
                 fontsize=12.5, color=INK, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return save(fig, path)


# ---------------------------------------------------------------- 4 主流程
def main():
    print("=" * 76)
    print("波士顿房价预测｜线性回归（手写批量 / 随机梯度下降）")
    print("=" * 76)

    # ---- 4.1 读取与探查
    df, feats, target = load_boston_df()
    print(f"\n[数据] {df.shape[0]} 行 × {df.shape[1]} 列；"
          f"缺失值 {int(df.isna().sum().sum())} 个；重复行 {int(df.duplicated().sum())} 行")
    print(f"       目标 {target}：均值 {df[target].mean():.2f}，"
          f"范围 [{df[target].min():.1f}, {df[target].max():.1f}] 千美元")

    X, y = split_xy(df, feats, target)

    # ---- 4.2 划分
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"[划分] 训练 {len(y_tr)} / 测试 {len(y_te)}（random_state=42）")

    # ---- 4.3 标准化（只用训练集统计量）
    scaler = ZScoreScaler().fit(X_tr)
    Z_tr, Z_te = scaler.transform(X_tr), scaler.transform(X_te)

    # ---- 4.4 稳定性上界 → 自动选学习率
    A = np.c_[Z_tr, np.ones(len(Z_tr))]
    G = A.T @ A / len(A)
    lam_max = float(np.linalg.eigvalsh(G).max())
    lr_crit = 1.0 / lam_max
    print(f"[稳定] λmax(G) = {lam_max:.3f}，稳定上界 lr < {lr_crit:.3f}")

    # 闭式解作为参照（不是竞赛对手，只是用来判断 GD 有没有收敛到位）
    w_ols, *_ = np.linalg.lstsq(A, y_tr, rcond=None)
    j_star = float(np.mean((A @ w_ols - y_tr) ** 2))

    # ---- 4.5 批量梯度下降：取上界的 60%，兼顾速度与稳健
    lr_bgd = 0.6 * lr_crit
    bgd = LinearRegressionGD(lr=lr_bgd, epochs=600, batch_size=None, shuffle=False)
    bgd.fit(Z_tr, y_tr)
    print(f"[BGD] lr = {lr_bgd:.4f}，600 轮，共 {bgd.n_updates} 次参数更新，"
          f"耗时 {bgd.fit_time:.2f}s")

    # ---- 4.6 随机梯度下降：在训练集内再切一份验证集挑 lr 与衰减（不碰测试集）
    # 固定 lr 的 SGD 会停在“噪声底”上（MSE 被 lr 的大小锁死），必须配合学习率衰减
    # 单次验证划分只有 63 个样本，选参噪声很大；改用 5 折交叉验证
    kf = KFold(n_splits=5, shuffle=True, random_state=7)
    best = None
    for lr in [0.003, 0.01, 0.03]:
        for dec in [0.01, 0.05, 0.2]:
            scores = []
            for i_tr, i_va in kf.split(Z_tr):
                m = LinearRegressionGD(lr=lr, epochs=150, batch_size=1, lr_decay=dec,
                                       random_state=42).fit(Z_tr[i_tr], y_tr[i_tr])
                if m.diverged:
                    scores = [np.inf]
                    break
                scores.append(float(np.mean((m.predict(Z_tr[i_va]) - y_tr[i_va]) ** 2)))
            vm = float(np.mean(scores))
            if best is None or vm < best[2]:
                best = (lr, dec, vm)
    lr_sgd, dec_sgd = best[0], best[1]
    print(f"[SGD] 5 折交叉验证选出 lr = {lr_sgd:g}，衰减系数 = {dec_sgd:g}"
          f"（CV MSE {best[2]:.2f}）")

    sgd = LinearRegressionGD(lr=lr_sgd, epochs=600, batch_size=1, lr_decay=dec_sgd,
                             random_state=42)
    sgd.fit(Z_tr, y_tr)
    print(f"      600 轮，共 {sgd.n_updates} 次参数更新，耗时 {sgd.fit_time:.2f}s")

    # ---- 4.7 评估
    res = {}
    for name, model in [("BGD", bgd), ("SGD", sgd)]:
        pred_tr, pred_te = model.predict(Z_tr), model.predict(Z_te)
        res[name] = {"train": metrics(y_tr, pred_tr), "test": metrics(y_te, pred_te),
                     "time": model.fit_time, "updates": model.n_updates,
                     "lr": model.lr, "lr_decay": getattr(model, "lr_decay", 0.0),
                     "loss": model.loss_history.tolist()}
    res["OLS"] = {"test": metrics(y_te, np.c_[Z_te, np.ones(len(Z_te))] @ w_ols),
                  "j_star": j_star}

    print(f"\n{'模型':<8}{'train MSE':>10}{'train R²':>10}{'test MSE':>10}"
          f"{'test R²':>9}{'test RMSE':>10}{'test MAE':>9}{'耗时s':>8}")
    for name in ["BGD", "SGD", "OLS"]:
        r = res[name]
        if name == "OLS":
            t = r["test"]
            print(f"{'闭式解 OLS':<8}{'—':>10}{'—':>10}{t['mse']:>10.3f}{t['r2']:>9.4f}"
                  f"{t['rmse']:>10.3f}{t['mae']:>9.3f}{'—':>8}")
        else:
            a, b = r["train"], r["test"]
            print(f"{name:<8}{a['mse']:>10.3f}{a['r2']:>10.4f}{b['mse']:>10.3f}"
                  f"{b['r2']:>9.4f}{b['rmse']:>10.3f}{b['mae']:>9.3f}{r['time']:>8.2f}")

    # ---- 4.8 可视化
    plot_curves(res["BGD"]["loss"], res["SGD"]["loss"], j_star,
                FIG / "fig5_1_bgd_sgd_curves.png")
    plot_predictions(y_te, bgd.predict(Z_te), sgd.predict(Z_te),
                     FIG / "fig5_2_predictions.png")
    plot_residuals(y_te, bgd.predict(Z_te), sgd.predict(Z_te),
                   FIG / "fig5_3_residuals.png")
    plot_comparison(res, FIG / "fig5_4_comparison.png")

    (HERE / "results.json").write_text(
        json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "loss"}
                    for k, v in res.items()} |
                   {"setup": {"n_train": len(y_tr), "n_test": len(y_te),
                              "lr_bgd": lr_bgd, "lr_sgd": lr_sgd,
                              "lambda_max": lam_max, "lr_crit": lr_crit,
                              "j_star": j_star}},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 4.9 结论
    b_bgd, b_sgd = res["BGD"]["test"], res["SGD"]["test"]
    print("\n[结论]")
    print(f"  · BGD 稳定收敛到闭式解附近（训练 MSE {res['BGD']['train']['mse']:.2f} vs "
          f"J* {j_star:.2f}），测试 MSE {b_bgd['mse']:.2f}、R² {b_bgd['r2']:.3f}；")
    print(f"  · SGD 在同样的 600 轮里更新 {sgd.n_updates} 次，测试 MSE {b_sgd['mse']:.2f}、"
          f"R² {b_sgd['r2']:.3f}，与 BGD 相差 MSE {abs(b_sgd['mse'] - b_bgd['mse']):.2f}、"
          f"R² {abs(b_sgd['r2'] - b_bgd['r2']):.3f}；单步计算量只有 1/{len(y_tr)}，"
          f"但 600 轮的总耗时是 BGD 的 {sgd.fit_time / bgd.fit_time:.0f} 倍；")
    print(f"  · SGD 必须配合学习率衰减：不衰减时会停在 lr 决定的噪声底上，"
          f"这正是任务二里 SGD 固定 lr 精度偏差的原因。")
    print(f"\n图表写入 {FIG}\n指标写入 {HERE / 'results.json'}")


if __name__ == "__main__":
    main()
