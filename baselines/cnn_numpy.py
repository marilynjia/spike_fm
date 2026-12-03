"""Small temporal CNN in plain numpy (no PyTorch needed). Same architecture as the pilot:
Conv1d(neurons->W,k=3)-ReLU-Conv1d(W->W,k=3)-ReLU-Flatten-Linear, AdamW, early stopping on validation MSE."""
import numpy as np


class NumpyCNN:
    def __init__(self, neurons, width, seed):
        rng = np.random.default_rng(seed)
        def u(fan_in, shape):
            b = 1 / np.sqrt(fan_in)
            return rng.uniform(-b, b, shape).astype(np.float32)
        self.p = dict(W1=u(3 * neurons, (3 * neurons, width)), b1=u(3 * neurons, width),
                      W2=u(3 * width, (3 * width, width)), b2=u(3 * width, width),
                      W3=u(7 * width, (7 * width,)), b3=u(7 * width, ()))
        self.width = width

    @staticmethod
    def _unfold(x):  # (B, T, C) -> (B, T-2, 3C), time-major windows of 3
        B, T, C = x.shape
        return np.lib.stride_tricks.sliding_window_view(x, 3, axis=1).transpose(0, 1, 3, 2).reshape(B, T - 2, 3 * C)

    def forward(self, x, keep=False):
        p = self.p
        U1 = self._unfold(x)
        Z1 = U1 @ p["W1"] + p["b1"]
        H1 = np.maximum(Z1, 0)
        U2 = self._unfold(H1)
        Z2 = U2 @ p["W2"] + p["b2"]
        H2 = np.maximum(Z2, 0)
        out = H2.reshape(len(x), -1) @ p["W3"] + p["b3"]
        if keep:
            self.cache = (U1, Z1, H1, U2, Z2, H2)
        return out

    def predict(self, x, batch=2048):
        return np.concatenate([self.forward(x[i:i + batch]) for i in range(0, len(x), batch)])

    def grads(self, x, y):
        out = self.forward(x, keep=True)
        U1, Z1, H1, U2, Z2, H2 = self.cache
        B, W = len(x), self.width
        d = (2.0 / B) * (out - y)
        g = {}
        g["W3"] = H2.reshape(B, -1).T @ d
        g["b3"] = d.sum()
        dZ2 = (d[:, None] * self.p["W3"][None, :]).reshape(B, 7, W) * (Z2 > 0)
        g["W2"] = U2.reshape(-1, 3 * W).T @ dZ2.reshape(-1, W)
        g["b2"] = dZ2.sum((0, 1))
        dU2 = dZ2 @ self.p["W2"].T            # (B, 7, 3W)
        dH1 = np.zeros_like(H1)
        for k in range(3):
            dH1[:, k:k + 7, :] += dU2[:, :, k * W:(k + 1) * W]
        dZ1 = dH1 * (Z1 > 0)
        g["W1"] = U1.reshape(-1, U1.shape[-1]).T @ dZ1.reshape(-1, W)
        g["b1"] = dZ1.sum((0, 1))
        return g


def train_cnn(x, y, vx, vy, width=32, lr=1e-3, weight_decay=1e-2, seed=42, epochs=40, patience=7, batch=256):
    """x: (samples, 11, neurons) standardized; y standardized. Returns (model, best_val_mse, best_epoch)."""
    x = np.ascontiguousarray(x, dtype=np.float32); vx = np.ascontiguousarray(vx, dtype=np.float32)
    y = y.astype(np.float32); vy = vy.astype(np.float32)
    m = NumpyCNN(x.shape[2], width, seed)
    rng = np.random.default_rng(seed + 1000)
    b1, b2, eps = 0.9, 0.999, 1e-8
    mom = {k: np.zeros_like(v) for k, v in m.p.items()}
    vel = {k: np.zeros_like(v) for k, v in m.p.items()}
    step = 0
    best, best_epoch, best_state, last_improve = np.inf, 0, None, 1
    history_mse = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(y))
        for i in range(0, len(y), batch):
            j = order[i:i + batch]
            g = m.grads(x[j], y[j])
            step += 1
            for k in m.p:
                m.p[k] = m.p[k] * (1 - lr * weight_decay)          # AdamW decoupled decay
                mom[k] = b1 * mom[k] + (1 - b1) * g[k]
                vel[k] = b2 * vel[k] + (1 - b2) * g[k] ** 2
                mh = mom[k] / (1 - b1 ** step); vh = vel[k] / (1 - b2 ** step)
                m.p[k] = (m.p[k] - lr * mh / (np.sqrt(vh) + eps)).astype(np.float32)
        mse = float(np.mean((m.predict(vx) - vy) ** 2))
        if not np.isfinite(mse):
            break
        if epoch == 1 or mse < min(history_mse) - 1e-4:
            last_improve = epoch
        history_mse.append(mse)
        if mse < best:
            best, best_epoch = mse, epoch
            best_state = {k: v.copy() for k, v in m.p.items()}
        if epoch - last_improve >= patience:
            break
    m.p = best_state
    return m, best, best_epoch
