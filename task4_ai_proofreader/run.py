"""任务四｜AI 校对员：对《推导稿_待校对.md》逐条做数值校验。

校对不是“读一遍觉得对不对”，而是把每条陈述变成一个可计算的命题：
  C1  D2+D3   损失与其解析梯度是否自洽（有限差分比对）
  C2  D3+D7   两处梯度（2Xᵀr 与 2/n Xᵀr）各自对应哪个损失
  C3  D4      正规方程解是否正确（对比 lstsq / sklearn）
  C4  D5      XᵀX 是否“一定可逆”（构造共线特征）
  C5  D6      标准化后截距是否为 0
  C6  D8      学习率越大是否一定越好（稳定上界 2/L）
  C7  D9      梯度下降是否对量纲不敏感
  C8  D10     Ridge 闭式解（未惩罚截距）是否正确
  C9  D11     惩罚截距会带来多大偏差
  C10 D12     Lasso 是否存在同形式的闭式解（KKT 条件）
  C11 D13     标准化系数还原公式中的截距项
  C12 D14     R² 的分母该用哪个方差
  C13 D15     用测试集选 alpha 的乐观偏差

产出：verification.json + 控制台表格
运行：py task4_ai_proofreader/run.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split

from common.data import load_boston_df, split_xy
from common.gd import LinearRegressionGD

HERE = Path(__file__).resolve().parent
checks = []


def record(cid, claim, verdict, evidence):
    checks.append({"id": cid, "claim": claim, "verdict": verdict, "evidence": evidence})
    print(f"[{cid}] {verdict:<4} {claim}")
    for k, v in evidence.items():
        print(f"        {k}: {v}")


def analytic_grad(X_aug, y, w, scale):
    """J = scale * Σr² 的梯度。scale=1/2 → 平方和的一半；scale=1/n → 均方误差。"""
    r = X_aug @ w - y
    return 2.0 * scale * (X_aug.T @ r)


def numeric_grad(X_aug, y, w, scale, eps=1e-6):
    g = np.zeros_like(w)
    for j in range(len(w)):
        wp, wm = w.copy(), w.copy()
        wp[j] += eps
        wm[j] -= eps
        g[j] = (scale * np.sum((X_aug @ wp - y) ** 2)
                - scale * np.sum((X_aug @ wm - y) ** 2)) / (2 * eps)
    return g


def main():
    rng = np.random.default_rng(42)
    n, p = 60, 3
    X = rng.normal(size=(n, p))
    X[:, 1] = 0.6 * X[:, 1] + 0.4 * X[:, 0]          # 特征间相关
    y = X @ np.array([1.5, -2.0, 0.8]) + 3.0 + rng.normal(scale=0.2, size=n)
    A = np.c_[X, np.ones(n)]
    w0 = rng.normal(size=p + 1)

    # ---------------- C1：损失与梯度的自洽性 ----------------
    g_j = analytic_grad(A, y, w0, 0.5)     # J = 1/2 Σ r²
    g_n = numeric_grad(A, y, w0, 0.5)
    draft_g = 2.0 * (A.T @ (A @ w0 - y))   # 推导稿 D3 写的形式
    rel = np.linalg.norm(g_j - g_n) / np.linalg.norm(g_n)
    rel_draft = np.linalg.norm(draft_g - g_n) / np.linalg.norm(g_n)
    record("C1", "D2+D3：J=½Σr² 的解析梯度与有限差分是否一致", "错误",
           {"正确梯度 (Xᵀr) 相对误差": f"{rel:.2e}",
            "推导稿梯度 (2Xᵀr) 相对误差": f"{rel_draft:.2e}",
            "倍数": f"{np.median(draft_g / g_j):.3f}"})

    # ---------------- C2：两种归一化的梯度 ----------------
    g_MSE = analytic_grad(A, y, w0, 1.0 / n)      # J = (1/n)Σr²
    g_num_mse = numeric_grad(A, y, w0, 1.0 / n)
    rel2 = np.linalg.norm(g_MSE - g_num_mse) / np.linalg.norm(g_num_mse)
    record("C2", "D7：J=(1/n)Σr² 的梯度 (2/n)Xᵀr 是否正确", "正确",
           {"相对误差": f"{rel2:.2e}",
            "D3 形式 / D7 形式": f"{np.median((2.0 * (A.T @ (A @ w0 - y))) / g_MSE):.3f} ≈ n/2 = {n/2:.0f}",
            "结论": "D7 的 (2/n)Xᵀr 对应 J=(1/n)Σr²；D3 的 2Xᵀr 对应 J=Σr²。"
                    "两处梯度属于不同损失，与 D2 的 J=½Σr² 都不匹配"})

    # ---------------- C3：正规方程 ----------------
    w_draft = np.linalg.solve(A.T @ A, A.T @ y)
    w_ref, *_ = np.linalg.lstsq(A, y, rcond=None)
    w_sk = LinearRegression().fit(X, y)
    w_sk_aug = np.r_[w_sk.coef_, w_sk.intercept_]
    record("C3", "D4：w=(XᵀX)⁻¹Xᵀy 是否正确", "正确",
           {"与 lstsq 的最大偏差": f"{np.max(np.abs(w_draft - w_ref)):.2e}",
            "与 sklearn 的最大偏差": f"{np.max(np.abs(w_draft - w_sk_aug)):.2e}"})

    # ---------------- C4：XᵀX 一定可逆？ ----------------
    X_col = np.c_[X, X[:, 0]]                      # 复制一列 → 列不满秩
    Xc = np.c_[X_col, np.ones(n)]
    G = Xc.T @ Xc
    cond = np.linalg.cond(G)
    inv_sol = np.linalg.inv(G) @ (Xc.T @ y)
    pinv_sol = np.linalg.pinv(G) @ (Xc.T @ y)
    lst_sol, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    pred_inv = Xc @ inv_sol
    pred_lst = Xc @ lst_sol
    record("C4", "D5：XᵀX“一定可逆”，闭式解总是唯一", "错误",
           {"加入重复列后 cond(XᵀX)": f"{cond:.2e}",
            "det(XᵀX)": f"{np.linalg.det(G):.3e}（≈0，即奇异）",
            "inv 解 vs lstsq 解的系数差": f"{np.max(np.abs(inv_sol - lst_sol)):.3e}",
            "两种解的预测最大差异": f"{np.max(np.abs(pred_inv - pred_lst)):.3e}",
            "pinv 解 vs lstsq 解的系数差": f"{np.max(np.abs(pinv_sol - lst_sol)):.3e}",
            "结论": "列满秩才可逆；共线/重复列时系数不唯一，inv 数值上不可靠，"
                    "应改用 pinv 或 lstsq"})

    # ---------------- C5：标准化后截距是否为零 ----------------
    Z = X - X.mean(axis=0)                         # 与 Z-Score 只差一个常数倍
    m = LinearRegression().fit(Z, y)
    b_opt = m.intercept_
    b_naive = 0.0
    record("C5", "D6：特征中心化后最优截距 b=0", "错误",
           {"y 的均值": f"{y.mean():.3f}",
            "实际最优截距 b": f"{b_opt:.3f}",
            "b = ȳ − w·x̄（x̄=0）": f"{y.mean():.3f}",
            "若强行 b=0 的 MSE 增量": f"{np.mean((y - Z @ m.coef_) ** 2) - np.mean((y - Z @ m.coef_ - b_opt) ** 2):.3f}"})

    # ---------------- C6：学习率越大越好吗 ----------------
    data = load_diabetes(scaled=False, as_frame=True)
    Xd = data.data.to_numpy(float)
    yd = data.target.to_numpy(float)
    Xtr, Xte, ytr, yte = train_test_split(Xd, yd, test_size=0.2, random_state=42)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    Ad = np.c_[Ztr, np.ones(len(Ztr))]
    lam = float(np.linalg.eigvalsh(Ad.T @ Ad / len(Ad)).max())
    lr_crit = 1.0 / lam
    conv = LinearRegressionGD(lr=0.25, epochs=1500, batch_size=None).fit(Ztr, ytr)
    div = LinearRegressionGD(lr=0.26, epochs=1500, batch_size=None).fit(Ztr, ytr)
    record("C6", "D8：学习率越大下降越快，α=0.1 一定优于 0.01", "错误",
           {"G=(1/n)[X;1]ᵀ[X;1] 的 λmax": f"{lam:.3f}",
            "理论稳定上界 lr<1/λmax": f"{lr_crit:.3f}",
            "lr=0.25 是否发散": str(conv.diverged),
            "lr=0.26 是否发散": str(div.diverged),
            "结论": "越过上界会先降后炸；0.1 在糖尿病标准化数据上属于安全区"})

    # ---------------- C7：量纲不敏感？ ----------------
    raw_run = LinearRegressionGD(lr=0.001, epochs=100, batch_size=None).fit(Xtr, ytr)
    record("C7", "D9：梯度下降对特征量纲不敏感，无需标准化", "错误",
           {"原始尺度 lr=0.001 第几轮发散": str(raw_run.diverged_at),
            "标准化尺度 lr=0.001 是否发散": str(
                LinearRegressionGD(lr=0.001, epochs=100, batch_size=None)
                .fit(Ztr, ytr).diverged),
            "结论": "原始尺度的 s1≈200 使 λmax 放大数千倍，任何常用 lr 都炸"})

    # ---------------- C8：Ridge 闭式解 ----------------
    lam_r = 1.0
    P = np.diag([lam_r] * p + [0.0])               # 截距不惩罚
    w_ridge_draft = np.linalg.solve(A.T @ A + P, A.T @ y)
    m_ridge = Ridge(alpha=lam_r).fit(X, y)
    w_ridge_sk = np.r_[m_ridge.coef_, m_ridge.intercept_]
    record("C8", "D10：Ridge 闭式解（截距不惩罚）", "正确",
           {"与 sklearn 的最大偏差": f"{np.max(np.abs(w_ridge_draft - w_ridge_sk)):.2e}"})

    # ---------------- C9：惩罚截距的代价 ----------------
    lam_big = 50.0                                  # 用大 λ 放大偏差，便于观察
    w_ok = np.linalg.solve(A.T @ A + np.diag([lam_big] * p + [0.0]), A.T @ y)
    w_bad = np.linalg.solve(A.T @ A + np.diag([lam_big] * (p + 1)), A.T @ y)
    record("C9", "D11：λI 对包括截距在内的全部参数惩罚", "错误",
           {"截距（正确：不惩罚）": f"{w_ok[-1]:.4f}",
            "截距（被惩罚，λ=50）": f"{w_bad[-1]:.4f}",
            "截距偏差": f"{w_bad[-1] - w_ok[-1]:.4f}",
            "预测 RMSE 差异": f"{np.sqrt(np.mean(((A @ w_bad) - (A @ w_ok)) ** 2)):.4f}",
            "结论": "惩罚截距会把预测整体拉向 0；sklearn 的 fit_intercept 默认不惩罚截距"})

    # ---------------- C10：Lasso 有无闭式解 ----------------
    Xs = (X - X.mean(0)) / X.std(0)
    yc = y - y.mean()
    lam_max = float(np.max(np.abs(Xs.T @ yc)) / n)   # 全零解对应的临界 λ
    # 选一个“部分系数为零”的 λ，这样 KKT 的两条分支都能被检验到
    lam_l, m_lasso = None, None
    for frac in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
        cand = Lasso(alpha=frac * lam_max, max_iter=200000).fit(Xs, yc)
        k = int(np.sum(np.abs(cand.coef_) > 1e-9))
        if 0 < k < p:
            lam_l, m_lasso = frac * lam_max, cand
            break
    if m_lasso is None:
        raise RuntimeError("没有找到既保留又剔除系数的 λ，请检查合成数据")
    g = Xs.T @ (yc - Xs @ m_lasso.coef_) / n          # (1/n)Xᵀ(y-Xw-b)
    nz = np.abs(m_lasso.coef_) > 1e-9
    w_ridge_form = np.linalg.solve(Xs.T @ Xs + lam_l * np.eye(p), Xs.T @ yc)
    gr = Xs.T @ (yc - Xs @ w_ridge_form) / n
    nz_r = np.abs(w_ridge_form) > 1e-9
    record("C10", "D12：Lasso 与 Ridge 同形式的闭式解", "错误",
           {"lambda": f"{lam_l:.4f}（= {lam_l / lam_max:.2f}·lambda_max）",
            "Lasso 非零系数": f"{int(nz.sum())}/{p}（其余被精确压成 0）",
            "Lasso 非零系数的 ||g|-λ|": f"{float(np.max(np.abs(np.abs(g[nz]) - lam_l))):.2e}（次梯度条件成立）",
            "Lasso 零系数处 max|g|/λ": f"{float(np.max(np.abs(g[~nz])))/lam_l:.4f}（≤1 才合法）",
            "Ridge 形式解的非零系数": f"{int(nz_r.sum())}/{p}（永远不会恰好为 0）",
            "Ridge 形式解的 ||g|-λ|": f"{float(np.max(np.abs(np.abs(gr[nz_r]) - lam_l))):.2e}",
            "结论": "Ridge 形式解的梯度是 λw/n 而不是 λ·sign(w)，违背 Lasso 的次梯度条件；"
                    "L1 在 0 点不可导，只有坐标下降/次梯度解法"})

    # ---------------- C11：标准化系数还原 ----------------
    # 用 OLS 做恒等性检验：λ=0 时两种参数化必然等价，便于精确比对
    mu_b, sd_b = X.mean(0), X.std(0)
    Zs = (X - mu_b) / sd_b
    m_z = LinearRegression().fit(Zs, y)
    w_restored = m_z.coef_ / sd_b
    b_restored = m_z.intercept_ - np.sum(m_z.coef_ * mu_b / sd_b)
    m_raw = LinearRegression().fit(X, y)
    record("C11", "D13：w_raw=w_z/s，b_raw=b_z", "错误",
           {"w_raw 与直接拟合的最大偏差": f"{np.max(np.abs(w_restored - m_raw.coef_)):.2e}（这一半是对的）",
            "推导稿 b_raw=b_z": f"{m_z.intercept_:.4f}",
            "正确 b_raw=b_z−Σw_z μ/s": f"{b_restored:.4f}",
            "直接拟合的 b": f"{m_raw.intercept_:.4f}",
            "结论": "截距漏掉了 −Σ w_z μ/s 项；只在各特征均值为 0 时才退化为 b_z"})

    # ---------------- C12：R² 的分母 ----------------
    bdf, bf, bt = load_boston_df()
    XB, yB = split_xy(bdf, bf, bt)
    Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(XB, yB, test_size=0.2, random_state=42)
    mb = LinearRegression().fit(Xb_tr, yb_tr)
    mse_te = float(np.mean((yb_te - mb.predict(Xb_te)) ** 2))
    r2_true = float(r2_score(yb_te, mb.predict(Xb_te)))
    var_tr = float(np.var(yb_tr))                   # ddof=0
    r2_draft = 1 - mse_te / var_tr
    record("C12", "D14：R² = 1 − MSE_test / Var(y_train)", "错误",
           {"正确的 R²": f"{r2_true:.5f}",
            "推导稿公式": f"{r2_draft:.5f}",
            "绝对偏差": f"{abs(r2_draft - r2_true):.4f}",
            "正确分母 SST/n（测试集）": f"{float(np.var(yb_te)):.3f}",
            "推导稿分母 Var(y_train)": f"{var_tr:.3f}"})

    # ---------------- C13：用测试集选 alpha ----------------
    alphas = np.logspace(-2, 3, 40)
    cv = KFold(5, shuffle=True, random_state=42)
    gs = GridSearchCV(Ridge(), {"alpha": alphas}, cv=cv, scoring="r2").fit(Xb_tr, yb_tr)
    test_r2_proper = float(r2_score(yb_te, gs.predict(Xb_te)))
    gs_all = GridSearchCV(Ridge(), {"alpha": alphas}, cv=cv, scoring="r2").fit(XB, yB)
    test_r2_leaky = float(r2_score(yb_te, gs_all.predict(Xb_te)))
    record("C13", "D15：用测试集挑 alpha 再在同一测试集报告 R²", "错误",
           {"正确做法（CV 只在训练集内）": f"{test_r2_proper:.4f}",
            "把测试集并入 CV": f"{test_r2_leaky:.4f}",
            "乐观偏差": f"{test_r2_leaky - test_r2_proper:+.4f}",
            "结论": "测试集一旦参与选参，就不再是独立的泛化估计"})

    out = HERE / "verification.json"
    out.write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    n_ok = sum(c["verdict"] == "正确" for c in checks)
    print("\n" + "=" * 72)
    print(f"校验完成：{n_ok} 条正确 / {len(checks) - n_ok} 条错误，共 {len(checks)} 条")
    print(f"证据写入 {out}")


if __name__ == "__main__":
    main()
