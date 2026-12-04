"""任务二｜算法工程师：三组学习率对比 + 三种梯度下降对比。

数据：糖尿病数据集（442 条），80/20 划分，random_state=42
  A. 标准化后，批量梯度下降，lr ∈ {0.001, 0.01, 0.1}：收敛速度与稳定性
  B. 不标准化，同样三个 lr：量纲不统一导致发散（对照）
  C. 学习率边界扫描，与理论阈值 lr_crit = 1/λmax(G) 对照
  D. 批量 / 随机 / 小批量梯度下降，各自扫 lr，取最优后比较（随机方法 5 个种子取平均）

产出：figures/*.png + results.json
运行：py task2_algorithm_engineer/run.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt

from common.data import ZScoreScaler, load_diabetes_df, split_xy
from common.gd import LinearRegressionGD
from common.style import AXIS, INK, INK2, MUTED, SERIES, apply_style, save, tidy

apply_style()
HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

LR_SET = [0.001, 0.01, 0.1]
LR_COLOR = {0.001: SERIES[0], 0.01: SERIES[1], 0.1: SERIES[2]}


def ols_solution(X, y):
    A = np.c_[X, np.ones(len(X))]
    w, *_ = np.linalg.lstsq(A, y, rcond=None)
    return w[:-1], w[-1]


def smooth(h, k):
    """滑动平均（两端用边缘值填充，避免卷积在首尾把曲线拉向 0）。"""
    h = np.asarray(h, dtype=float)
    k = max(1, int(k))
    if k == 1:
        return h
    pad = np.concatenate([np.full(k - 1, h[0]), h, np.full(k - 1, h[-1])])
    return np.convolve(pad, np.ones(k) / k, mode="valid")[: len(h)]


def first_epoch_below(loss, target, tol=1.02, window=None):
    """损失（滑动窗口平均后）首次降到 target×tol 以内的 epoch。

    随机/小批量梯度下降的损失曲线本身在抖动，直接取“第一次低于阈值”会被
    噪声骗到；先做滑动平均再判断，三种方法的度量口径才一致。
    """
    h = np.asarray(loss, dtype=float)
    if window:
        h = smooth(h, window)
    idx = np.where(h <= target * tol)[0]
    return int(idx[0]) if len(idx) else None


# ---------------------------------------------------------------- 图 A
def plot_lr_curves(runs, j_star, title, path, note=None, ymax=None, show_end=True):
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for lr, rec in runs.items():
        h = np.asarray(rec["loss"], dtype=float)
        x = np.arange(len(h))
        ok = np.isfinite(h)
        color = LR_COLOR.get(lr, MUTED)
        ax.plot(x[ok], h[ok], color=color, lw=2, label=f"lr = {lr:g}")
        if not ok.all():
            i = int(np.where(~ok)[0][0])
            xp, yp = x[i - 1], h[i - 1]
            ax.plot(xp, yp, "o", color=color, ms=6,
                    markeredgecolor="#fcfcfb", markeredgewidth=1.4)
            ax.annotate(f"第 {rec.get('diverged_at', i)} 轮发散", (xp, yp),
                        textcoords="offset points", xytext=(8, 4),
                        color=color, fontsize=9)
        elif show_end and lr == max(runs):
            ax.annotate(f"{h[-1]:.0f}", (x[-1], h[-1]), textcoords="offset points",
                        xytext=(7, 0), color=color, fontsize=9, va="center")
    ax.axhline(j_star, color=AXIS, lw=1)
    ax.annotate(f"闭式解最优损失 J* = {j_star:.0f}", (0, j_star),
                textcoords="offset points", xytext=(4, -14), color=MUTED, fontsize=9)
    ax.set_yscale("log")
    if ymax:
        ax.set_ylim(top=ymax)
    tidy(ax, title=title, xlabel="迭代轮次 epoch", ylabel="训练集 MSE（对数轴）",
         grid_axis="both")
    ax.legend(loc="upper right")
    if note:
        fig.text(0.01, -0.06, note, color=INK2, fontsize=9)
    return save(fig, path)


# ---------------------------------------------------------------- 图 B
def plot_raw_small_multiples(runs, title, path, note=None):
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4), sharey=True)
    for ax, (lr, rec) in zip(axes, runs.items()):
        h = np.asarray(rec["loss"], dtype=float)
        ok = np.isfinite(h)
        ax.plot(np.arange(len(h))[ok], h[ok], color=SERIES[7], lw=2, marker="o",
                ms=4, markeredgecolor="#fcfcfb", markeredgewidth=0.8)
        ax.set_yscale("log")
        ax.set_title(f"lr = {lr:g}", loc="left", fontsize=10.5)
        ax.set_xlabel("epoch")
        ax.set_xlim(-0.5, 7.5)
        ax.set_ylim(1e2, max(h[ok][-1] * 80, 1e8))
        ax.text(0.95, 0.86, f"第 {rec.get('diverged_at', len(h) - 1)} 轮 w 溢出",
                transform=ax.transAxes, ha="right", va="top",
                color=SERIES[7], fontsize=8.5)
        tidy(ax, grid_axis="y")
        ax.set_yticks([1e0, 1e4, 1e8, 1e12])
    axes[0].set_ylabel("训练集 MSE（对数轴）")
    fig.suptitle(title, x=0.02, ha="left", fontsize=12.5, color=INK, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    if note:
        fig.text(0.01, -0.02, note, color=INK2, fontsize=9)
    return save(fig, path)


# ---------------------------------------------------------------- 图 C
def plot_boundary_small_multiples(records, lr_crit, title, path):
    n = len(records)
    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.5 * rows),
                             sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, r in zip(axes, records):
        h = np.asarray(r["loss"], dtype=float)
        ok = np.isfinite(h)
        color = SERIES[7] if r["diverged"] else SERIES[0]
        ax.plot(np.arange(len(h))[ok], h[ok], color=color, lw=1.6)
        ax.set_yscale("log")
        ax.set_ylim(5e2, 1e10)
        ax.set_title(f"lr = {r['lr']:g}", loc="left", fontsize=9.5, pad=3)
        ax.tick_params(labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(True, axis="y")
        ax.grid(False, axis="x")
        if r["diverged"]:
            imin = int(np.nanargmin(h))
            ax.plot(imin, h[imin], "o", color=color, ms=5,
                    markeredgecolor="#fcfcfb", markeredgewidth=1.2)
            ax.annotate("先降", (imin, h[imin]), textcoords="offset points",
                        xytext=(-5, -13), ha="right", color=color, fontsize=8.5)
            ax.annotate("后炸", (r["diverged_at"], h[ok][-1]),
                        textcoords="offset points", xytext=(-5, 5),
                        ha="right", color=color, fontsize=8.5)
        else:
            ax.annotate("收敛", (0, h[0]), textcoords="offset points",
                        xytext=(4, 6), color=SERIES[0], fontsize=8.5)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(title, x=0.02, ha="left", fontsize=12.5, color=INK, weight="bold")
    fig.text(0.02, 0.895, f"理论稳定上界 lr_crit = 1/λmax(G) ≈ {lr_crit:.2f}"
             "：越过它，损失先下降、随后反弹发散", color=INK2, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    return save(fig, path)


# ---------------------------------------------------------------- 图 D
def plot_gd_variants(results, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4),
                             gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    for i, (name, rec) in enumerate(results.items()):
        h = np.asarray(rec["loss"], dtype=float)
        x = np.arange(len(h))
        ax.plot(x, h, color=SERIES[i], lw=0.9, alpha=0.3)
        k = max(3, len(h) // 50)
        if len(h) < k:
            k = 1
        ax.plot(x, smooth(h, k), color=SERIES[i], lw=2,
                label=f"{name}（lr={rec['lr']:g}）")
    ax.set_yscale("log")
    tidy(ax, title="三种梯度下降的收敛曲线（细线原始、粗线平滑）",
         xlabel="迭代轮次 epoch", ylabel="训练集 MSE（对数轴）", grid_axis="both")
    ax.legend(loc="upper right")

    ax = axes[1]
    names = list(results.keys())
    times = [results[n]["time"] for n in names]
    ypos = np.arange(len(names))
    ax.barh(ypos, times, color=[SERIES[i] for i in range(len(names))],
            height=0.46, edgecolor="#fcfcfb", linewidth=2)
    ax.set_yticks(ypos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    for y, t in zip(ypos, times):
        ax.annotate(f"{t:.2f} s", (t, y), textcoords="offset points",
                    xytext=(6, 0), va="center", fontsize=9, color=INK2)
    tidy(ax, title="训练耗时（同样 300 轮）", xlabel="秒", grid_axis="x")
    ax.set_xlim(0, max(times) * 1.22)
    fig.tight_layout()
    return save(fig, path)


# ---------------------------------------------------------------- 主流程
def main():
    df, feats, target = load_diabetes_df()
    X, y = split_xy(df, feats, target)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = ZScoreScaler().fit(X_tr)
    Z_tr, Z_te = scaler.transform(X_tr), scaler.transform(X_te)

    j_star = LinearRegressionGD.mse(Z_tr, y_tr, *ols_solution(Z_tr, y_tr))

    A = np.c_[Z_tr, np.ones(len(Z_tr))]
    G = A.T @ A / len(A)
    lam_max = float(np.linalg.eigvalsh(G).max())
    lr_crit = 1.0 / lam_max

    out = {"setup": {"n_train": len(Z_tr), "n_test": len(Z_te),
                     "n_features": len(feats), "j_star": j_star,
                     "lambda_max_G": lam_max, "lr_crit": lr_crit}}

    # ---------------- A ----------------
    runs_a = {}
    for lr in LR_SET:
        m = LinearRegressionGD(lr=lr, epochs=1500, batch_size=None).fit(Z_tr, y_tr)
        pred = m.predict(Z_te)
        ss = np.sum((pred - y_te) ** 2)
        runs_a[lr] = {
            "loss": m.loss_history.tolist(),
            "final_loss": float(m.loss_history[-1]),
            "final_test_mse": float(ss / len(y_te)),
            "r2_test": float(1 - ss / np.sum((y_te - y_te.mean()) ** 2)),
            "epoch_to_j_star": first_epoch_below(m.loss_history, j_star),
            "time": m.fit_time, "diverged": m.diverged,
        }
    plot_lr_curves(runs_a, j_star,
                   "实验 A｜标准化之后：三个学习率的收敛曲线（批量 GD，1500 轮）",
                   FIG / "fig2_1_lr_standardized.png",
                   note="Z-Score 把各特征拉到同一量纲后，lr=0.1 依然稳定收敛 —— "
                        "是否发散由 λmax(G) 决定，不是“学习率大就一定炸”。")
    out["A_standardized_lr"] = {str(k): {kk: vv for kk, vv in v.items() if kk != "loss"}
                                for k, v in runs_a.items()}
    (HERE / "curves_A.json").write_text(
        json.dumps({str(k): v["loss"] for k, v in runs_a.items()}), encoding="utf-8")

    # ---------------- B ----------------
    runs_b = {}
    for lr in LR_SET:
        m = LinearRegressionGD(lr=lr, epochs=400, batch_size=None).fit(X_tr, y_tr)
        runs_b[lr] = {"loss": m.loss_history.tolist(),
                      "final_loss": None if m.diverged else float(m.loss_history[-1]),
                      "diverged": m.diverged,
                      "diverged_at": m.diverged_at}
    j_star_raw = LinearRegressionGD.mse(X_tr, y_tr, *ols_solution(X_tr, y_tr))
    plot_raw_small_multiples(
        runs_b, "实验 B｜未标准化：原始量纲下三个学习率全部发散",
        FIG / "fig2_2_lr_raw.png",
        note=f"原始尺度下 s1≈200、s5≈4.5；G 的最大特征值被大尺度特征主导，"
             f"稳定上界只剩 ~1e-5 量级，因此连 lr=0.001 都炸。")
    out["B_raw_lr"] = {str(k): {kk: vv for kk, vv in v.items() if kk != "loss"}
                       for k, v in runs_b.items()}

    # ---------------- C ----------------
    # 网格刻意在临界值 0.252 附近加密：刚好越过时才会出现“先降后炸”的完整形态
    lr_grid = [0.05, 0.15, 0.2, 0.24, 0.25, 0.26, 0.28, 0.3, 0.5, 1.0]
    records = []
    for lr in lr_grid:
        m = LinearRegressionGD(lr=lr, epochs=1200, batch_size=None).fit(Z_tr, y_tr)
        h = m.loss_history
        records.append({"lr": lr, "diverged": bool(m.diverged),
                        "diverged_at": m.diverged_at,
                        "loss": h.tolist(),
                        "min_loss": float(np.nanmin(h))})
    plot_boundary_small_multiples(
        records, lr_crit,
        "实验 C｜学习率边界扫描：lr 越过 1/λmax(G) 后先降后炸",
        FIG / "fig2_3_lr_boundary.png")
    out["C_boundary"] = {"records": [{k: v for k, v in r.items() if k != "loss"}
                                     for r in records],
                         "first_diverged": next((r["lr"] for r in records
                                                 if r["diverged"]), None)}

    # ---------------- D ----------------
    EPOCHS_D = 300
    seeds = [42, 7, 2024, 314, 1234]
    configs = {"批量 BGD": dict(batch_size=None),
               "随机 SGD": dict(batch_size=1),
               "小批量 MBGD": dict(batch_size=32)}
    results = {}
    sweep_all = {}
    for name, kw in configs.items():
        sweep = []
        for lr in LR_SET:
            train_mses, test_mses, times, update_counts = [], [], [], []
            curve_model = None
            div = False
            for s in seeds:
                m = LinearRegressionGD(lr=lr, epochs=EPOCHS_D, random_state=s,
                                       **kw).fit(Z_tr, y_tr)
                if m.diverged:
                    div = True
                    continue
                train_mses.append(float(m.loss_history[-1]))
                test_mses.append(float(np.mean((m.predict(Z_te) - y_te) ** 2)))
                times.append(m.fit_time)
                update_counts.append(m.n_updates)
                if curve_model is None:
                    curve_model = m
            if not train_mses:
                sweep.append({"lr": lr, "diverged": True, "train_mse": None,
                              "test_mse": None, "time": None})
                continue
            sweep.append({"lr": lr, "diverged": div,
                          "train_mse": float(np.mean(train_mses)),
                          "train_mse_std": float(np.std(train_mses)),
                          "test_mse": float(np.mean(test_mses)),
                          "test_mse_std": float(np.std(test_mses)),
                          "time": float(np.mean(times)),
                          "updates": int(np.mean(update_counts))})
        sweep_all[name] = sweep
        # 以“训练集损失最低”为选参标准（不看测试集，避免泄漏）
        best = min((r for r in sweep if r["train_mse"] is not None),
                   key=lambda r: r["train_mse"])
        m = LinearRegressionGD(lr=best["lr"], epochs=EPOCHS_D, random_state=seeds[0],
                               **kw).fit(Z_tr, y_tr)
        results[name] = {"lr": best["lr"], "loss": m.loss_history.tolist(),
                         "time": best["time"], "updates": best["updates"],
                         "train_mse": best["train_mse"],
                         "test_mse": best["test_mse"],
                         "test_mse_std": best["test_mse_std"],
                         "epoch_to_j_star": first_epoch_below(
                             m.loss_history, j_star, window=max(1, EPOCHS_D // 20))}
    plot_gd_variants(results, FIG / "fig2_4_gd_variants.png")
    out["D_variants"] = {k: {kk: vv for kk, vv in v.items() if kk != "loss"}
                         for k, v in results.items()}
    out["D_sweep"] = sweep_all
    (HERE / "out.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                   encoding="utf-8")

    # ---------------- 控制台 ----------------
    print("=" * 80)
    print("任务二｜算法工程师：学习率对比 + 三种梯度下降对比（糖尿病数据集）")
    print("=" * 80)
    print(f"训练/测试 {len(Z_tr)}/{len(Z_te)} | 闭式解 J* = {j_star:.3f} | "
          f"λmax(G) = {lam_max:.3f} | 理论 lr_crit = {lr_crit:.3f}")

    print("\n[A] 标准化后（批量 GD，1500 轮）")
    print(f"{'lr':>6} {'train MSE':>11}{'test MSE':>10}{'test R²':>9}"
          f"{'到J* epoch':>12}{'耗时 s':>8}")
    for lr, r in runs_a.items():
        print(f"{lr:>6g} {r['final_loss']:>11.1f}{r['final_test_mse']:>10.1f}"
              f"{r['r2_test']:>9.4f}{str(r['epoch_to_j_star']):>12}{r['time']:>8.2f}")

    print("\n[B] 未标准化（批量 GD，400 轮上限）")
    for lr, r in runs_b.items():
        print(f"  lr={lr:g}: " + (f"发散于第 {r['diverged_at']} 轮"
                                  if r["diverged"] else f"收敛 {r['final_loss']:.1f}"))

    print(f"\n[C] 边界扫描：首个发散 lr = {out['C_boundary']['first_diverged']}"
          f"（理论 lr_crit = {lr_crit:.3f}）")
    for r in records:
        print(f"  lr={r['lr']:<4g} " + ("发散" if r["diverged"]
              else f"收敛，min MSE={r['min_loss']:.1f}"))

    print("\n[D] 三种梯度下降（同一 300 轮，lr 扫描 + 5 种子）")
    for name, sw in sweep_all.items():
        print(f"  {name}:")
        for r in sw:
            if r["diverged"] or r["train_mse"] is None:
                print(f"    lr={r['lr']:g}: 发散")
            else:
                print(f"    lr={r['lr']:g}: train {r['train_mse']:.1f} "
                      f"test {r['test_mse']:.1f}±{r['test_mse_std']:.1f} "
                      f"耗时 {r['time']:.2f}s")
    print(f"\n  采用（按训练损失选参）:")
    print(f"  {'方法':<12}{'lr':>6}{'train MSE':>11}{'test MSE':>11}"
          f"{'±':>6}{'到J*轮':>8}{'更新次数':>10}{'耗时s':>8}")
    for k, v in results.items():
        print(f"  {k:<12}{v['lr']:>6g}{v['train_mse']:>11.1f}{v['test_mse']:>11.1f}"
              f"±{v['test_mse_std']:>5.1f}{str(v['epoch_to_j_star']):>8}"
              f"{v['updates']:>10}{v['time']:>8.2f}")
    print(f"\n图表: {FIG}")


if __name__ == "__main__":
    main()
