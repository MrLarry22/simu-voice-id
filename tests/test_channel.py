import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simuvoice import channel as ch, metrics  # noqa: E402

rng = np.random.default_rng(0)
t = np.arange(16000) / 16000
X = (0.5 * np.sin(2 * np.pi * (300 * t + 450 * t ** 2))).astype(np.float32)   # 300-1200 Hz sweep, never repeats


def test_gsm_round_trip_keeps_length_and_signal():
    y = ch.phone_call(X)
    assert len(y) == len(X)
    lag = max(range(-200, 200), key=lambda k: np.dot(X[2000:14000], np.roll(y, k)[2000:14000]))
    assert abs(lag) <= 40
    assert np.corrcoef(X[2000:14000], np.roll(y, lag)[2000:14000])[0, 1] > 0.9


def test_gsm_is_13_kbps():
    f = ch.gsm_encode(ch.to_pcm8k(X))
    assert f.shape == (50, 33)               # 50 frames a second, 33 bytes each


def test_phone_call_removes_high_band():
    hi = np.sin(2 * np.pi * 6000 * t).astype(np.float32) * 0.5
    assert ch.phone_call(hi).std() < 0.05 * hi.std()


def test_loss_rate_is_as_asked():
    for r in (0.05, 0.10):
        assert abs(ch.loss_mask(200_000, r, rng).mean() - r) < 0.006


def test_noise_level():
    n = rng.standard_normal(len(X)).astype(np.float32)
    y = ch.add_noise(X * 0.1, n, 10)
    got = 10 * np.log10(np.mean((X * 0.1) ** 2) / np.mean((y - X * 0.1) ** 2))
    assert abs(got - 10) < 0.1


def test_error_rates():
    g, i = np.array([.8, .9, .7, .6]), np.array([.1, .2, .3, .65])
    e, thr = metrics.eer(g, i)
    assert e == 0.25
    assert metrics.frr(g, .75) == 0.5 and metrics.far(i, .6) == 0.25
    big = rng.standard_normal(10_000)
    assert metrics.far(big, metrics.threshold_at_far(big, .01)) <= .01
