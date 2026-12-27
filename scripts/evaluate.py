"""Score the trials from run_experiment.py and write results/results.json.

Every threshold and the digit recogniser are fitted on one half of the speakers and
tested on the other half, then the halves swap. No speaker is in both, except as one of
the six background voices in the babble conditions.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simuvoice import data, digits, metrics  # noqa: E402

FAR_TARGET, N_BOOT, SEED = 0.01, 2000, 2027
CONDS = ["clean", "narrowband", "gsm", "gsm_loss5", "gsm_loss10", "gsm_babble10", "gsm_babble5"]
ENROL = ["clean", "gsm"]


def trials(S, ids, enrol, cond):
    """genuine[s, p] and impostor[s, other, p] scores inside one fold."""
    M = np.stack([S[s][f"enrol_{enrol}"] for s in ids])
    P = np.stack([S[s][f"emb_{cond}"] for s in ids])
    sc = np.einsum("md,spd->msp", M, P)
    n = len(ids)
    g = sc[np.arange(n), np.arange(n)]
    i = np.stack([np.delete(sc[k], k, 0) for k in range(n)])
    return g, i


def ci(values_by_speaker, rng):
    v = np.asarray(values_by_speaker, float)
    b = v[rng.integers(0, len(v), (N_BOOT, len(v)))].mean(1)
    return [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])]


def boot_eer(G, I, rng, n=400):
    out = []
    for _ in range(n):
        k = rng.integers(0, len(G), len(G))
        out.append(metrics.eer(G[k].ravel(), I[k].ravel())[0])
    return [round(float(x), 4) for x in np.percentile(out, [2.5, 97.5])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--out", type=Path, default=Path("results/results.json"))
    a = p.parse_args()
    rng = np.random.default_rng(SEED)
    meta = json.loads((a.work / "meta.json").read_text())
    S = {s: dict(np.load(a.work / f"scored_{s}.npz")) for s in sorted(meta)}
    A, B = data.folds(meta)
    halves = [(A, B), (B, A)]
    female = np.array([meta[s]["gender"] == "female" for _, ev in halves for s in ev])
    R = {"n_speakers": len(S), "n_female": int(female.sum()), "far_target": FAR_TARGET,
         "probes_per_speaker": int(S[A[0]]["truth"].shape[0]), "digits_per_probe": int(S[A[0]]["truth"].shape[1])}

    # --- speaker verification -------------------------------------------------
    ver, hist, bins = [], {}, np.round(np.arange(-0.5, 1.0001, 0.01), 2)
    for en in ENROL:
        for c in CONDS + ["gsm_len2", "gsm_len4"]:
            G, I, fr0, fa0, fr1, fa1, t0s, t1s = [], [], [], [], [], [], [], []
            for dev, ev in halves:
                t0 = metrics.threshold_at_far(trials(S, dev, "clean", "clean")[1].ravel(), FAR_TARGET)
                t1 = metrics.threshold_at_far(trials(S, dev, en, c)[1].ravel(), FAR_TARGET)
                g, i = trials(S, ev, en, c)
                G.append(g); I.append(i.reshape(len(g), -1)); t0s.append(t0); t1s.append(t1)
                fr0.append((g < t0).mean(1)); fa0.append((i >= t0).mean((1, 2)))
                fr1.append((g < t1).mean(1)); fa1.append((i >= t1).mean((1, 2)))
            G, I = np.concatenate(G), np.concatenate(I)
            fr0, fa0, fr1, fa1 = map(np.concatenate, (fr0, fa0, fr1, fa1))
            ver.append({"enrol": en, "cond": c, "genuine_trials": G.size, "impostor_trials": I.size,
                        "eer": round(metrics.eer(G.ravel(), I.ravel())[0], 4), "eer_ci": boot_eer(G, I, rng),
                        "studio_thr": [round(t, 4) for t in t0s], "channel_thr": [round(t, 4) for t in t1s],
                        "frr_studio_thr": round(fr0.mean(), 4), "frr_studio_thr_ci": ci(fr0, rng), "far_studio_thr": round(fa0.mean(), 4),
                        "frr_channel_thr": round(fr1.mean(), 4), "frr_channel_thr_ci": ci(fr1, rng), "far_channel_thr": round(fa1.mean(), 4),
                        "frr_channel_thr_female": round(fr1[female].mean(), 4), "frr_channel_thr_male": round(fr1[~female].mean(), 4),
                        "frr_studio_thr_female": round(fr0[female].mean(), 4), "frr_studio_thr_male": round(fr0[~female].mean(), 4)})
            hist[f"{en}|{c}"] = {"g": np.histogram(np.clip(G, bins[0], .9999), bins)[0].tolist(),
                                    "i": np.histogram(np.clip(I, bins[0], .9999), bins)[0].tolist()}
    R["verification"] = ver

    # --- digits and the combined gate ----------------------------------------
    preds, dig = {}, []
    for dev, ev in halves:
        train = ["gsm", "gsm_loss5", "gsm_loss10", "gsm_babble10"]
        X = np.concatenate([S[s][f"feat_{c}"].reshape(-1, S[s][f"feat_{c}"].shape[-1]) for c in train for s in dev])
        y = np.concatenate([S[s]["truth"].ravel() for c in train for s in dev])
        clf = digits.classifier().fit(X, y)
        for c in CONDS + ["gsm_replay"]:
            for s in ev:
                f = S[s][f"feat_{c}"]
                preds[s, c] = clf.predict(f.reshape(-1, f.shape[-1])).reshape(f.shape[:2])
    ids = [s for _, ev in halves for s in ev]
    for c in CONDS + ["gsm_replay"]:
        ok = [(preds[s, c] == S[s]["truth"]).mean() for s in ids]
        dig.append({"cond": c, "accuracy": round(float(np.mean(ok)), 4), "ci": ci(ok, rng),
                    "female": round(float(np.mean(np.array(ok)[female])), 4), "male": round(float(np.mean(np.array(ok)[~female])), 4)})
    R["digits"] = dig

    gate = []
    for en in ENROL:
        thr = {}
        for dev, ev in halves:
            t = metrics.threshold_at_far(trials(S, dev, en, "gsm")[1].ravel(), FAR_TARGET)
            thr.update({s: t for s in ev})
        for allowed in (0, 1, 2):
            row = {"enrol": en, "errors_allowed": allowed}
            for c in ["gsm", "gsm_loss5", "gsm_loss10", "gsm_babble10", "gsm_babble5"]:
                v = np.array([(S[s][f"emb_{c}"] @ S[s][f"enrol_{en}"]) >= thr[s] for s in ids])
                d = np.array([(preds[s, c] != S[s]["truth"]).sum(1) <= allowed for s in ids])
                row[c] = {"voice_ok": round(v.mean(), 4), "digits_ok": round(d.mean(), 4),
                          "both_ok": round((v & d).mean(), 4), "both_ci": ci((v & d).mean(1), rng)}
            v = np.array([(S[s]["emb_gsm_replay"] @ S[s][f"enrol_{en}"]) >= thr[s] for s in ids])
            D = 5000
            wrong = np.stack([(preds[s, "gsm_replay"][:, None] != rng.integers(0, 10, (v.shape[1], D, 6))).sum(2) <= allowed for s in ids])
            row["replay"] = {"trials": int(v.size), "voice_ok": round(v.mean(), 4), "voice_ci": ci(v.mean(1), rng),
                             "random_challenges_per_trial": D, "digits_ok": float(f"{wrong.mean():.2e}"),
                             "both_ok": float(f"{(v[:, :, None] & wrong).mean():.2e}")}
            gate.append(row)
    R["gate"] = gate
    a.out.parent.mkdir(exist_ok=True)
    a.out.write_text(json.dumps(R, indent=1))
    (a.out.parent / "scores.json").write_text(json.dumps({"bins": bins.tolist(), "hist": hist}))
    for v in ver:
        print(f"{v['enrol']:6}{v['cond']:14} EER {v['eer']:.3f} {v['eer_ci']}  studio thr FRR {v['frr_studio_thr']:.3f} FAR {v['far_studio_thr']:.4f}"
              f" | tuned FRR {v['frr_channel_thr']:.3f} FAR {v['far_channel_thr']:.4f} F/M {v['frr_channel_thr_female']:.3f}/{v['frr_channel_thr_male']:.3f}")
    for d in dig:
        print("digits", d)
    for g in gate:
        print(g)


if __name__ == "__main__":
    main()
