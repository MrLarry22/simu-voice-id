"""Biometric error rates. Higher score = more likely the claimed speaker."""
import numpy as np


def frr(genuine, thr):
    return float(np.mean(np.asarray(genuine) < thr))


def far(impostor, thr):
    return float(np.mean(np.asarray(impostor) >= thr))


def eer(genuine, impostor):
    g, i = np.sort(genuine), np.sort(impostor)
    t = np.unique(np.concatenate([g, i]))
    fr = np.searchsorted(g, t, "left") / len(g)
    fa = 1 - np.searchsorted(i, t, "left") / len(i)
    k = np.argmin(np.abs(fr - fa))
    return float((fr[k] + fa[k]) / 2), float(t[k])


def threshold_at_far(impostor, target):
    """Lowest threshold whose false-accept rate on `impostor` is at most `target`."""
    i = np.sort(impostor)
    k = int(np.ceil(len(i) * (1 - target)))
    return float(np.nextafter(i[min(k, len(i) - 1)], np.inf)) if k < len(i) else float(i[-1] + 1e-6)
