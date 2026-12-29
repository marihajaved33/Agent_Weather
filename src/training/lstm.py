import numpy as np
import torch
from torch import nn

from src.pipeline.columns import TARGETS
from src.training.data import kind
from src.training.metrics import circular_errors, scores, to_angle


class Net(nn.Module):
    def __init__(self, n_in, n_out, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


def lstm_features(feats):
    """The 48h window already carries history, so drop lag, rolling and diff columns."""
    bad = ("_lag_", "_roll_", "_diff_", "lag_", "roll_", "diff_")
    return [c for c in feats if not any(k in c for k in bad)]


def run_lstm(df, train, val, test, feats, win=48, epochs=30, hidden=64, seed=42, patience=4):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tcols = [f"target_{t}" for t in TARGETS]
    X, Y = df[feats].to_numpy(float), df[tcols].to_numpy(float)

    tr = df.index.get_indexer(train.index)
    tr = tr[tr >= 0]
    mu, sd = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0) + 1e-6
    X = np.nan_to_num((X - mu) / sd)

    ymu, ysd = np.nanmean(Y[tr], 0), np.nanstd(Y[tr], 0) + 1e-6
    Yn = np.nan_to_num((Y - ymu) / ysd).astype("float32")
    ymask = ~np.isnan(Y)

    idx = np.arange(win - 1, len(X))
    xt = torch.tensor(np.stack([X[i - win + 1 : i + 1] for i in idx]).astype("float32"))
    yt = torch.tensor(Yn[idx])
    ym = torch.tensor(ymask[idx].astype("float32"))
    pos = {int(i): k for k, i in enumerate(idx)}

    def sel(part):
        ix = df.index.get_indexer(part.index)
        return np.array([pos[int(i)] for i in ix if i >= 0 and int(i) in pos], dtype=int)

    s_tr, s_va, s_te = sel(train), sel(val), sel(test)
    net = Net(X.shape[1], Y.shape[1], hidden)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)

    def masked_mse(pred_t, target_t, mask_t):
        diff = (pred_t - target_t) ** 2 * mask_t
        denom = mask_t.sum().clamp_min(1.0)
        return diff.sum() / denom

    best, bad, best_state = float("inf"), 0, None
    for _ in range(epochs):
        net.train()
        perm = np.random.permutation(s_tr)
        for b in range(0, len(perm), 128):
            ids = perm[b : b + 128]
            opt.zero_grad()
            loss = masked_mse(net(xt[ids]), yt[ids], ym[ids])
            if torch.isfinite(loss):
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            v = masked_mse(net(xt[s_va]), yt[s_va], ym[s_va]).item()
        if np.isfinite(v) and v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: x.detach().clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        net.load_state_dict(best_state)

    with torch.no_grad():
        pred = net(xt[s_te]).cpu().numpy() * ysd + ymu

    test_idx = df.index[idx[s_te]]
    pack = {
        "state": best_state,
        "mu": mu,
        "sd": sd,
        "ymu": ymu,
        "ysd": ysd,
        "win": win,
        "hidden": hidden,
        "test_index": test_idx,
    }
    return pred, pack


def lstm_rows(pred, test):
    test_idx = getattr(test, "_lstm_test_index", None)
    if test_idx is not None:
        tdf = test.loc[test_idx]
    elif len(pred) != len(test):
        tdf = test.iloc[-len(pred) :]
    else:
        tdf = test

    rows = []
    for j, t in enumerate(TARGETS):
        p = pred[:, j]
        p = np.clip(p, 0, 1) if t == "rain" else (np.clip(p, 0, None) if t == "precip" else p)
        rows.append(
            {
                "model": "lstm",
                "split": "test",
                "target": t,
                **scores(tdf[f"target_{t}"], p, kind(t)),
            }
        )
    s, c = pred[:, TARGETS.index("wind_dir_sin")], pred[:, TARGETS.index("wind_dir_cos")]
    truth = to_angle(tdf["target_wind_dir_sin"], tdf["target_wind_dir_cos"])
    rows.append(
        {
            "model": "lstm",
            "split": "test",
            "target": "wind_dir_deg",
            **circular_errors(truth, to_angle(s, c)),
        }
    )
    return rows
