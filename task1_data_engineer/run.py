"""任务一｜数据工程师：加载糖尿病与波士顿房价数据集。

产出：
  figures/fig1_1_diabetes_dist.png   糖尿病：10 特征 + 目标的分布
  figures/fig1_2_boston_dist.png     波士顿：13 特征 + 目标的分布
  figures/fig1_3_correlation.png     两个数据集的特征-目标相关性（发散色阶）
  figures/fig1_4_zscore.png          标准化前 / 后的量纲对比
  results.json                       规模、缺失值、标准化校验等可核对的数字
运行：py task1_data_engineer/run.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common.data import (BOSTON_FEATURES, BOSTON_TARGET, DIABETES_FEATURES,
                         DIABETES_TARGET, ZScoreScaler, load_boston_df,
                         load_diabetes_df, profile)
from common.style import DIVERGING, GRID, INK, INK2, MUTED, SERIES, apply_style, save, tidy

apply_style()
HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)


def plot_distributions(df, features, target, title, path, ncols=4):
    cols = features + [target]
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 2.35 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, c in zip(axes, cols):
        v = df[c].to_numpy()
        color = SERIES[1] if c == target else SERIES[0]
        ax.hist(v, bins=28, color=color, edgecolor=SURFACE_EDGE, linewidth=0.6)
        ax.set_title(f"{c}", loc="left", fontsize=10, pad=4)
        ax.grid(True, axis="y")
        ax.grid(False, axis="x")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8, colors=MUTED)
        ax.set_yticks([])
    for ax in axes[len(cols):]:
        ax.axis("off")
    fig.suptitle(title, x=0.02, ha="left", fontsize=13, color=INK, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return save(fig, path)


def plot_corr(df, features, target, title, path):
    c = df[features + [target]].corr()
    fig, ax = plt.subplots(figsize=(7.4, 6.3))
    im = ax.imshow(c.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(c.columns)))
    ax.set_yticks(range(len(c.columns)))
    labels = c.columns[:-1].tolist() + [target]
    ax.set_xticklabels(labels, rotation=90, fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("皮尔逊相关系数", color=INK2, fontsize=9)
    cb.outline.set_edgecolor(GRID)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    for s in ax.spines.values():
        s.set_visible(False)
    return save(fig, path)


def plot_zscore_effect(df, features, target, title, path):
    scaler = ZScoreScaler().fit(df[features].to_numpy(dtype=float))
    Z = scaler.transform(df[features].to_numpy(dtype=float))
    before = df[features].to_numpy(dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    for i, f in enumerate(features):
        jitter = np.linspace(-0.12, 0.12, len(before))
        axes[0].scatter(before[:, i], np.full(len(before), i) + jitter,
                        s=6, color=SERIES[i], alpha=0.35, linewidths=0)
        axes[1].scatter(Z[:, i], np.full(len(Z), i) + jitter,
                        s=6, color=SERIES[i], alpha=0.35, linewidths=0)
    for ax, t in zip(axes, ("标准化前（原始量纲）", "Z-Score 标准化后")):
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features)
        tidy(ax, title=t, grid_axis="x")
    if before.min() > 0:
        axes[0].set_xscale("log")
        axes[0].set_xlabel("取值（对数轴）")
    else:
        axes[0].set_xscale("symlog", linthresh=1)
        axes[0].set_xlabel("取值（对称对数轴）")
    axes[1].set_xlabel("z 值（单位：标准差）")
    fig.suptitle(title, x=0.02, ha="left", fontsize=13, color=INK, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return save(fig, path)


SURFACE_EDGE = "#fcfcfb"


def main():
    results = {}

    # ---------------- 糖尿病 ----------------
    dia_df, dia_features, dia_target = load_diabetes_df()
    dia_prof = profile(dia_df, dia_features, dia_target)

    Xd = dia_df[dia_features].to_numpy(dtype=float)
    scaler = ZScoreScaler().fit(Xd)
    Zd = scaler.transform(Xd)

    plot_distributions(
        dia_df, dia_features, dia_target,
        "糖尿病数据集：10 个特征 + 目标变量的分布（原始量纲，n = %d）" % len(dia_df),
        FIG / "fig1_1_diabetes_dist.png")
    plot_corr(dia_df, dia_features, dia_target,
              "糖尿病数据集：特征与目标的相关性矩阵",
              FIG / "fig1_3_diabetes_corr.png")
    plot_zscore_effect(dia_df, ["bmi", "bp", "s1", "s5"],
                       dia_target,
                       "Z-Score 的作用：把量纲差异极大的特征拉到同一尺度",
                       FIG / "fig1_4_diabetes_zscore.png")

    results["diabetes"] = {
        "profile": dia_prof,
        "feature_meanings": DIABETES_FEATURES,
        "target_meaning": DIABETES_TARGET,
        "zscore_check": {
            "mean_abs_max_after": float(np.abs(Zd.mean(axis=0)).max()),
            "std_min_after": float(Zd.std(axis=0, ddof=0).min()),
            "std_max_after": float(Zd.std(axis=0, ddof=0).max()),
            "raw_value_range": [float(Xd.min()), float(Xd.max())],
        },
        "target_stats": {
            "min": float(dia_df[dia_target].min()),
            "mean": float(dia_df[dia_target].mean()),
            "max": float(dia_df[dia_target].max()),
            "std": float(dia_df[dia_target].std()),
        },
        "corr_with_target": dia_df[dia_features + [dia_target]].corr()[dia_target]
                                   .drop(dia_target).round(4).to_dict(),
    }

    # ---------------- 波士顿 ----------------
    bos_df, bos_features, bos_target = load_boston_df()
    bos_prof = profile(bos_df, bos_features, bos_target)

    Xb = bos_df[bos_features].to_numpy(dtype=float)
    Zb = ZScoreScaler().fit(Xb).transform(Xb)

    plot_distributions(
        bos_df, bos_features, bos_target,
        "波士顿房价数据集：13 个特征 + medv 的分布（原始量纲，n = %d）" % len(bos_df),
        FIG / "fig1_2_boston_dist.png")
    plot_corr(bos_df, bos_features, bos_target,
              "波士顿房价数据集：特征与 medv 的相关性矩阵",
              FIG / "fig1_3_boston_corr.png")
    plot_zscore_effect(bos_df, ["crim", "tax", "rm", "dis"],
                       bos_target,
                       "波士顿房价：量纲相差数个数量级（如 tax≈400 与 chas∈{0,1}）",
                       FIG / "fig1_4_boston_zscore.png")

    results["boston"] = {
        "profile": bos_prof,
        "feature_meanings": BOSTON_FEATURES,
        "target_meaning": BOSTON_TARGET,
        "zscore_check": {
            "mean_abs_max_after": float(np.abs(Zb.mean(axis=0)).max()),
            "std_min_after": float(Zb.std(axis=0, ddof=0).min()),
            "std_max_after": float(Zb.std(axis=0, ddof=0).max()),
            "raw_value_range": [float(Xb.min()), float(Xb.max())],
        },
        "target_stats": {
            "min": float(bos_df[bos_target].min()),
            "mean": float(bos_df[bos_target].mean()),
            "max": float(bos_df[bos_target].max()),
            "std": float(bos_df[bos_target].std()),
        },
        "corr_with_target": bos_df[bos_features + [bos_target]].corr()[bos_target]
                                   .drop(bos_target).round(4).to_dict(),
    }

    out = HERE / "results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- 控制台摘要 ----------------
    print("=" * 72)
    print("任务一｜数据工程师：数据集加载与体检")
    print("=" * 72)
    for name, r in results.items():
        p = r["profile"]
        print(f"\n[{name}] 规模 {p['n_rows']} 行 × {p['n_cols']} 列"
              f"（{p['n_features']} 特征 + 1 目标）")
        print(f"  缺失值总数: {p['missing_total']}   完全重复行: {p['duplicated_rows']}")
        print(f"  标准化后: |均值|max = {r['zscore_check']['mean_abs_max_after']:.2e}, "
              f"标准差 ∈ [{r['zscore_check']['std_min_after']:.3f}, "
              f"{r['zscore_check']['std_max_after']:.3f}]")
        print(f"  目标: min={r['target_stats']['min']:.3g} "
              f"mean={r['target_stats']['mean']:.3g} "
              f"max={r['target_stats']['max']:.3g}")
        top = sorted(r["corr_with_target"].items(), key=lambda kv: -abs(kv[1]))[:3]
        print("  与目标相关性最强: " + ", ".join(f"{k}={v:+.3f}" for k, v in top))
    print(f"\n图表已写入 {FIG}")
    print(f"结果已写入 {out}")


if __name__ == "__main__":
    main()
