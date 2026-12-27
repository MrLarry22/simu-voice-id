"""AudioMNIST: 60 speakers x 10 digits x 50 repetitions (we use repetitions 0-14)."""
import io
import json
import tarfile
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from . import SR

REPS = range(15)
ENROL_REPS, PROBE_REPS = range(0, 3), range(3, 15)
GAP = np.zeros(int(0.1 * SR), np.float32)   # pause between spoken digits


def prepare(tgz, out):
    """Read the AudioMNIST tarball and store 16 kHz int16 clips per speaker."""
    clips = {}
    with tarfile.open(tgz) as t:
        for m in t:
            if m.name.endswith("audioMNIST_meta.txt"):
                (out / "meta.json").write_bytes(t.extractfile(m).read())
            if not m.name.endswith(".wav"):
                continue
            digit, spk, rep = m.name.rsplit("/", 1)[1][:-4].split("_")
            if int(rep) not in REPS:
                continue
            sr, x = wavfile.read(io.BytesIO(t.extractfile(m).read()))
            x = resample_poly(x.astype(np.float32) / 32768, SR, sr)
            clips.setdefault(spk, {})[f"{digit}_{rep}"] = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    for spk, d in clips.items():
        np.savez(out / f"{spk}.npz", **d)
    return sorted(clips)


def load(out):
    meta = json.loads((out / "meta.json").read_text())
    return {s: {k: v.astype(np.float32) / 32768 for k, v in np.load(out / f"{s}.npz").items()}
            for s in sorted(meta)}, meta


def utterance(clips, items):
    """Join clips with 100 ms pauses. Returns audio and the (start, end) of each digit."""
    parts, spans, pos = [GAP], [], len(GAP)
    for d, r in items:
        c = clips[f"{d}_{r}"]
        c = c * (0.5 / (np.abs(c).max() + 1e-9))
        spans.append((pos, pos + len(c)))
        parts += [c, GAP]
        pos += len(c) + len(GAP)
    return np.concatenate(parts), spans


def folds(meta, seed=2027):
    """Two speaker-disjoint halves with the same gender balance."""
    rng, a, b = np.random.default_rng(seed), [], []
    for g in ("female", "male"):
        ids = sorted(s for s in meta if meta[s]["gender"] == g)
        rng.shuffle(ids)
        a += ids[:len(ids) // 2]
        b += ids[len(ids) // 2:]
    return sorted(a), sorted(b)
