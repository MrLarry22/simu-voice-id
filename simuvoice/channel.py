"""Phone-call channel: real GSM 06.10 full-rate codec, frame loss, babble, loudspeaker replay.

All functions take and return float32 mono at 16 kHz unless the name says otherwise.
"""
import subprocess
import numpy as np
from scipy.signal import butter, fftconvolve, resample_poly, sosfiltfilt

from . import SR

GSM_SAMPLES = 160   # 20 ms at 8 kHz
GSM_BYTES = 33      # one full-rate frame


def _ffmpeg(args, data):
    return subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", *args],
                          input=data, stdout=subprocess.PIPE, check=True).stdout


def to_pcm8k(x16):
    x = resample_poly(x16, 1, 2)
    return (np.clip(x, -1, 1) * 32767).astype("<i2")


def from_pcm8k(pcm):
    return resample_poly(pcm.astype(np.float32) / 32768, 2, 1).astype(np.float32)


def gsm_encode(pcm8k):
    pad = -len(pcm8k) % GSM_SAMPLES
    pcm = np.pad(pcm8k, (0, pad))
    out = _ffmpeg(["-f", "s16le", "-ar", "8000", "-ac", "1", "-i", "-",
                   "-c:a", "libgsm", "-f", "gsm", "-"], pcm.tobytes())
    return np.frombuffer(out, np.uint8).reshape(-1, GSM_BYTES)


def gsm_decode(frames):
    out = _ffmpeg(["-f", "gsm", "-i", "-", "-f", "s16le", "-ar", "8000", "-ac", "1", "-"],
                  frames.tobytes())
    return np.frombuffer(out, "<i2")


def loss_mask(n, rate, rng, mean_burst=2.0):
    """Two-state Markov loss (bursty, like a fading 2G link) with the given average rate."""
    if rate <= 0:
        return np.zeros(n, bool)
    p_recover = 1 / mean_burst
    p_fail = rate * p_recover / (1 - rate)
    u, lost, state = rng.random(n), np.zeros(n, bool), False
    for i in range(n):
        state = u[i] >= p_recover if state else u[i] < p_fail
        lost[i] = state
    return lost


def conceal(frames, lost):
    """Repeat the last good frame for the first lost frame, then mute (after GSM 06.11)."""
    out, mute, run = frames.copy(), np.zeros(len(frames), bool), 0
    for i in np.flatnonzero(lost):
        run = run + 1 if i and lost[i - 1] else 1
        if run == 1 and i:
            out[i] = out[i - 1]
        else:
            mute[i] = True
            if i:
                out[i] = out[i - 1]
    return out, mute


def phone_call(x16, rng=None, loss=0.0):
    """16 kHz speech -> 8 kHz -> GSM full rate (with optional frame loss) -> 16 kHz."""
    n = len(x16)
    frames = gsm_encode(to_pcm8k(x16))
    mute = np.zeros(len(frames), bool)
    if loss:
        frames, mute = conceal(frames, loss_mask(len(frames), loss, rng))
    pcm = gsm_decode(frames).copy()
    pcm = pcm[:len(frames) * GSM_SAMPLES].reshape(-1, GSM_SAMPLES)
    pcm[mute[:len(pcm)]] = 0
    y = from_pcm8k(pcm.ravel())
    return np.pad(y, (0, max(0, n - len(y))))[:n]


def narrowband(x16):
    return from_pcm8k(to_pcm8k(x16))[:len(x16)]


def add_noise(x, noise, snr_db):
    g = np.sqrt(np.mean(x ** 2) / (np.mean(noise ** 2) + 1e-12) / 10 ** (snr_db / 10))
    return peak(x + g * noise)


def peak(x, level=0.9):
    m = np.abs(x).max()
    return (x * (level / m) if m > level else x).astype(np.float32)


def loudspeaker_replay(x, rng, rt60=0.3, lo=400, hi=6000, snr_db=25):
    """A recording played through a small phone loudspeaker in a small room (SIMULATED)."""
    sos = butter(2, [lo, hi], "band", fs=SR, output="sos")
    y = sosfiltfilt(sos, x)
    t = np.arange(int(rt60 * SR)) / SR
    ir = rng.standard_normal(len(t)) * 10 ** (-3 * t / rt60) * 0.05
    ir[0] = 1.0
    y = fftconvolve(y, ir)[:len(x)]
    y = y * (np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(y ** 2)) + 1e-9))
    return add_noise(y.astype(np.float32), rng.standard_normal(len(y)), snr_db)
