"""Small spoken-digit recogniser for the random-digit liveness challenge."""
import numpy as np
from scipy.fft import dct
from scipy.signal import stft
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import SR

N_FFT, HOP, N_MEL, N_CEP, N_T = 512, 160, 40, 20, 24


def _mel_bank(lo=200, hi=3600):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = inv(np.linspace(mel(lo), mel(hi), N_MEL + 2))
    f = np.fft.rfftfreq(N_FFT, 1 / SR)
    return np.stack([np.maximum(0, np.minimum((f - a) / (b - a), (c - f) / (c - b)))
                     for a, b, c in zip(pts, pts[1:], pts[2:])])


BANK = _mel_bank()   # 200-3600 Hz only: the band a phone call keeps


def features(x):
    x = np.pad(x, (0, max(0, N_FFT * 2 - len(x))))
    _, _, z = stft(x, SR, nperseg=400, noverlap=400 - HOP, nfft=N_FFT, boundary=None)
    m = np.log(BANK @ (np.abs(z) ** 2) + 1e-8)
    e = m.mean(0)
    keep = np.flatnonzero(e > e.max() - 5.5)
    m = m[:, keep[0]:keep[-1] + 1]
    c = dct(m, axis=0, norm="ortho")[:N_CEP]
    c = c - c.mean(1, keepdims=True)
    t = np.linspace(0, c.shape[1] - 1, N_T)
    i = np.floor(t).astype(int)
    j = np.minimum(i + 1, c.shape[1] - 1)
    c = c[:, i] * (1 - (t - i)) + c[:, j] * (t - i)
    return np.concatenate([c, np.gradient(c, axis=1)]).ravel().astype(np.float32)


def classifier():
    return make_pipeline(StandardScaler(), SVC(C=5, gamma="scale"))
