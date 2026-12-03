"""PyTorch version of the small temporal CNN (same architecture and training rule as cnn_numpy.py).
Used with `--cnn-backend torch`; runs on a GPU when one is available.
NOTE: written without PyTorch available for testing. Its first real test is the 3-session trial run on EC2;
compare its score with the numpy version on those sessions before trusting a long run."""
import numpy as np
import torch
from torch import nn


class _Model:
    def __init__(self, net, dev):
        self.net, self.dev = net, dev

    def predict(self, x, batch=4096):
        self.net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(x), batch):
                xb = torch.as_tensor(np.ascontiguousarray(x[i:i + batch]), dtype=torch.float32, device=self.dev)
                out.append(self.net(xb.transpose(1, 2)).squeeze(1).cpu().numpy())
        return np.concatenate(out)


def train_cnn(x, y, vx, vy, width=32, lr=1e-3, weight_decay=1e-2, seed=42, epochs=40, patience=7, batch=256):
    """x: (samples, 11, neurons) scaled counts; y scaled target. Returns (model, best validation MSE, best epoch)."""
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n = x.shape[2]
    net = nn.Sequential(nn.Conv1d(n, width, 3), nn.ReLU(), nn.Conv1d(width, width, 3), nn.ReLU(), nn.Flatten(),
                        nn.Linear(width * (x.shape[1] - 4), 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    X = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev).transpose(1, 2)
    Y = torch.as_tensor(np.asarray(y), dtype=torch.float32, device=dev)
    model = _Model(net, dev)
    best, best_epoch, best_state, last_improve, hist = np.inf, 0, None, 1, []
    gen = torch.Generator(device="cpu").manual_seed(seed + 1000)
    for epoch in range(1, epochs + 1):
        net.train(); perm = torch.randperm(len(Y), generator=gen).to(dev)
        for i in range(0, len(Y), batch):
            j = perm[i:i + batch]; opt.zero_grad()
            loss = ((net(X[j]).squeeze(1) - Y[j]) ** 2).mean(); loss.backward(); opt.step()
        mse = float(np.mean((model.predict(vx) - np.asarray(vy)) ** 2))
        if not np.isfinite(mse):
            break
        if epoch == 1 or mse < min(hist) - 1e-4:
            last_improve = epoch
        hist.append(mse)
        if mse < best:
            best, best_epoch = mse, epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if epoch - last_improve >= patience:
            break
    net.load_state_dict(best_state)
    return model, best, best_epoch
