"""Fill docs/template.html with the measured results and write docs/index.html."""
import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simuvoice import SR, data  # noqa: E402
from scripts.run_experiment import apply, babble  # noqa: E402

DIGITS, SPEAKER = [4, 7, 1, 9, 0, 3], "41"
CONDS = ["clean", "narrowband", "gsm", "gsm_loss5", "gsm_loss10", "gsm_babble10", "gsm_babble5"]
LIMITS = [
    ("Almost none of the voices are African", "All 60 speakers come from one public set of spoken English digits. 52 list a European origin and 2 an African one. Kenyan callers, Swahili and local accents are untested."),
    ("No real calls were recorded", "The 2G codec is the real one. The lost signal, the background voices and the loudspeaker are models of those effects."),
    ("Each person was recorded on one day", "A cold, ageing or a new handset would change a voice. None of that is measured here, so real use would do worse."),
    ("Replay is the easy attack", "Someone who joins single recorded digits together, or uses a cloned voice, could answer random digits. That is not tested."),
    ("Women were turned away more often in noise", "With loud voices nearby it was {f} of women and {m} of men. There are only 12 women in the data, so treat this as a warning, not a measurement."),
    ("Voice cannot be the only way in", "Some people cannot speak clearly or hear the prompt. Any real service needs a second route that works as well."),
]


def mp3(x):
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                        "-b:a", "40k", "-f", "mp3", "-"], input=(x * 0.9).astype("<f4").tobytes(), stdout=subprocess.PIPE, check=True)
    return base64.b64encode(r.stdout).decode()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path("work"))
    a = p.parse_args()
    R = json.loads((ROOT / "results/results.json").read_text())
    H = json.loads((ROOT / "results/scores.json").read_text())
    clips, meta = data.load(a.work)
    x, _ = data.utterance(clips[SPEAKER], [(d, 5) for d in DIGITS])
    others = [s for s in clips if s != SPEAKER]
    audio = {c: mp3(apply(c, x, babble(clips, others, len(x), np.random.default_rng(1)), np.random.default_rng(3))) for c in CONDS}
    v = {(r["enrol"], r["cond"]): r for r in R["verification"]}
    pc = lambda q: f"{100 * q:.{1 if q < .0995 else 0}f}%"
    loud = v["gsm", "gsm_babble5"]
    text = {
        "H1": "A phone call can still tell who is speaking. It can’t tell a person from a recording.",
        "LEAD": f"A test on 60 speakers, through the voice codec of a 2G call. With voices and pass mark set up on studio recordings, {pc(v['clean', 'gsm']['frr_studio_thr'])} of real callers were turned away on a clear call. With people enrolled by phone and the pass mark reset, {pc(v['gsm', 'gsm']['frr_channel_thr'])} were.",
        "H2A": "Set it up on the line it will be used on",
        "P2A": "Share of real callers turned away. Grey: voice enrolled in a studio, with the pass mark set there. Blue: voice enrolled by phone, with the pass mark set on that same line to let in about 1% of strangers.",
        "H2B": "Six random digits stop a simple replay",
        "P2B": "Voice match alone lets most recordings in. If the caller must also repeat digits chosen at that moment, an old recording gives the wrong ones. The check only works for real callers if it forgives a couple of misheard digits.",
        "LIMITS": "".join(f"<div><h3>{h}</h3><p>{t.format(f=pc(loud['frr_channel_thr_female']), m=pc(loud['frr_channel_thr_male']))}</p></div>" for h, t in LIMITS),
        "FOOT": f"{v['gsm', 'gsm']['genuine_trials']:,} real-caller trials and {v['gsm', 'gsm']['impostor_trials']:,} stranger trials for each line. Thresholds and the digit recogniser were fitted on half the speakers and tested on the other half, then swapped. The slider pools all speakers, so its figures differ slightly from the bars. The replay is simulated. Voices: AudioMNIST (Becker et al., 2023, MIT licence). Speaker model: WeSpeaker ResNet34, trained on VoxCeleb (CC BY 4.0). Code written with the help of an AI assistant.",
    }
    html = (ROOT / "docs/template.html").read_text()
    for k, t in text.items():
        html = html.replace(f"@@{k}@@", t)
    payload = {"ver": R["verification"], "gate": R["gate"], "bins": H["bins"], "hist": H["hist"], "audio": audio, "digits": DIGITS}
    html = html.replace("/*DATA*/null", json.dumps(payload, separators=(",", ":")))
    assert "@@" not in html
    (ROOT / "docs/index.html").write_text(html)
    print("docs/index.html", len(html) // 1024, "KB")


if __name__ == "__main__":
    main()
