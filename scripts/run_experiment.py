"""Run the whole study: build trials, pass them through the channel, score, write results.

    python scripts/run_experiment.py --tgz AudioMNIST.tgz --model speaker.onnx --work work
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simuvoice import channel as ch, data, digits  # noqa: E402

SEED, N_PROBE, N_DIGITS = 2027, 16, 6
ENROL = ["clean", "gsm"]
CONDITIONS = ["clean", "narrowband", "gsm", "gsm_loss5", "gsm_loss10",
              "gsm_babble10", "gsm_babble5", "gsm_replay"]
LENGTHS = [2, 4]


def apply(cond, x, babble, rng):
    if cond == "clean":
        return x
    if cond == "narrowband":
        return ch.narrowband(x)
    if cond.startswith("gsm_loss"):
        return ch.phone_call(x, rng, int(cond[8:]) / 100)
    if cond.startswith("gsm_babble"):
        return ch.phone_call(ch.add_noise(x, babble[:len(x)], int(cond[10:])))
    if cond == "gsm_replay":
        return ch.phone_call(ch.loudspeaker_replay(x, rng))
    return ch.phone_call(x)


def babble(clips, talkers, n, rng):
    """Six people talking at once. Talkers come from the other fold."""
    out = np.zeros(n, np.float32)
    for s in rng.choice(talkers, 6, replace=False):
        y = np.zeros(0, np.float32)
        while len(y) < n:
            y = np.concatenate([y, clips[s][f"{rng.integers(10)}_{rng.integers(3, 15)}"]])
        out += y[:n] / (y[:n].std() + 1e-9)
    return out / 6


def one_speaker(job):
    spk, other, work, model = job
    from simuvoice.embed import Embedder
    clips, _ = data.load(work)
    emb, rng = Embedder(model), np.random.default_rng([SEED, int(spk)])
    out = {}
    for e in ENROL:
        vs = []
        for r in data.ENROL_REPS:
            x, _ = data.utterance(clips[spk], [(d, r) for d in rng.permutation(10)])
            vs.append(emb(apply(e, x, None, rng)))
        v = np.mean(vs, 0)
        out[f"enrol_{e}"] = v / np.linalg.norm(v)
    pool = [(d, r) for d in range(10) for r in data.PROBE_REPS]
    pick = rng.permutation(len(pool))[:N_PROBE * N_DIGITS].reshape(N_PROBE, N_DIGITS)
    truth = np.array([[pool[i][0] for i in row] for row in pick])
    out["truth"] = truth
    for c in CONDITIONS:
        E, F = [], []
        L = {n: [] for n in LENGTHS}
        for row in pick:
            x, spans = data.utterance(clips[spk], [pool[i] for i in row])
            y = apply(c, x, babble(clips, other, len(x), rng), rng)
            E.append(emb(y))
            F.append([digits.features(y[a:b]) for a, b in spans])
            if c == "gsm":
                for n in LENGTHS:
                    L[n].append(emb(y[:spans[n - 1][1] + 1600]))
        out[f"emb_{c}"], out[f"feat_{c}"] = np.stack(E), np.stack(F)
        if c == "gsm":
            for n in LENGTHS:
                out[f"emb_gsm_len{n}"] = np.stack(L[n])
    np.savez(work / f"scored_{spk}.npz", **out)
    return spk


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tgz", type=Path)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    a.work.mkdir(exist_ok=True, parents=True)
    if not (a.work / "meta.json").exists():
        print("preparing", len(data.prepare(a.tgz, a.work)), "speakers", flush=True)
    meta = json.loads((a.work / "meta.json").read_text())
    A, B = data.folds(meta)
    jobs = [(s, B if s in A else A, a.work, a.model) for s in sorted(meta)
            if not (a.work / f"scored_{s}.npz").exists()]
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, s in enumerate(ex.map(one_speaker, jobs), 1):
            print(f"{i}/{len(jobs)} speaker {s}", flush=True)
