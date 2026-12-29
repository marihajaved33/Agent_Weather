import numpy as np
from scipy.stats import ks_2samp


def psi(ref, live, bins=10):
    """Population Stability Index. Rule of thumb: under 0.1 stable, 0.1-0.25 moderate, above 0.25 major shift."""
    ref, live = np.asarray(ref, float), np.asarray(live, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-4, None)
    l = np.clip(np.histogram(live, edges)[0] / len(live), 1e-4, None)
    return float(np.sum((l - r) * np.log(l / r)))


def ks(ref, live):
    stat, p = ks_2samp(ref, live)
    return float(stat), float(p)
