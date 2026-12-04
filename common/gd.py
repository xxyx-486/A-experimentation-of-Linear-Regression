"""手写梯度下降：批量 / 随机 / 小批量。

模型：ŷ = Xw + b（X 已标准化；b 作为独立参数，不与特征混在一起加减）
目标函数：MSE(w, b) = (1/n) Σ (ŷ_i - y_i)²
梯度：   ∂J/∂w = (2/n) Xᵀ(Xw + b - y)
         ∂J/∂b = (2/n) Σ (Xw + b - y)
"""
import time

import numpy as np


class LinearRegressionGD:
    def __init__(self, lr=0.01, epochs=1000, batch_size=None, shuffle=True,
                 random_state=42, record_every=1, lr_decay=0.0):
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size        # None -> 批量梯度下降
        self.shuffle = shuffle
        self.random_state = random_state
        self.record_every = record_every
        # 学习率衰减：第 t 轮的有效 lr = lr / (1 + lr_decay * t)
        # 随机梯度下降的噪声底与 lr 成正比，不衰减就永远收敛不到最优附近
        self.lr_decay = lr_decay
        self.w = None
        self.b = None
        self.loss_history = []
        self.diverged = False
        self.diverged_at = None
        self.n_updates = 0
        self.fit_time = 0.0

    # ---- 工具 ----
    @staticmethod
    def mse(X, y, w, b):
        return float(np.mean((X @ w + b - y) ** 2))

    @staticmethod
    def _grad(X, y, w, b):
        r = X @ w + b - y
        n = X.shape[0]
        return (2.0 / n) * (X.T @ r), (2.0 / n) * np.sum(r)

    # ---- 训练 ----
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X.shape
        rng = np.random.default_rng(self.random_state)
        self.w = np.zeros(p)
        self.b = float(np.mean(y))
        self.loss_history = []
        self.diverged = False
        self.diverged_at = None
        self.n_updates = 0
        bs = n if self.batch_size is None else max(1, int(self.batch_size))
        t0 = time.perf_counter()

        for epoch in range(self.epochs):
            lr_t = self.lr / (1.0 + self.lr_decay * epoch)
            order = rng.permutation(n) if self.shuffle else np.arange(n)
            for start in range(0, n, bs):
                idx = order[start:start + bs]
                Xb, yb = X[idx], y[idx]
                gw, gb = self._grad(Xb, yb, self.w, self.b)
                self.w -= lr_t * gw
                self.b -= lr_t * gb
                self.n_updates += 1

            if not np.all(np.isfinite(self.w)) or abs(self.b) > 1e12:
                self.diverged = True
                self.diverged_at = epoch
                self.loss_history.append(float("nan"))
                break

            if epoch % self.record_every == 0:
                self.loss_history.append(self.mse(X, y, self.w, self.b))

        self.fit_time = time.perf_counter() - t0
        self.loss_history = np.array(self.loss_history, dtype=float)
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.w + self.b


def fit_batch(X, y, lr, epochs):
    return LinearRegressionGD(lr=lr, epochs=epochs, batch_size=None).fit(X, y)


def fit_sgd(X, y, lr, epochs, seed=42):
    return LinearRegressionGD(lr=lr, epochs=epochs, batch_size=1,
                              random_state=seed).fit(X, y)


def fit_minibatch(X, y, lr, epochs, batch_size=32, seed=42):
    return LinearRegressionGD(lr=lr, epochs=epochs, batch_size=batch_size,
                              random_state=seed).fit(X, y)
