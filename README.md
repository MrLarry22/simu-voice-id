# simu-voice-id

[![Tests](https://github.com/MrLarry22/simu-voice-id/actions/workflows/ci.yml/badge.svg)](https://github.com/MrLarry22/simu-voice-id/actions/workflows/ci.yml)
[![Live Results](https://img.shields.io/badge/Live_Results-GitHub_Pages-257de0)](https://mrlarry22.github.io/simu-voice-id/)

**Can a voice check work over a basic phone call, and can it tell a live caller from a recording?**

Many liveness checks need a good camera. A basic phone has none, but it can make a call. This project measures what an ordinary 2G call does to speaker recognition, then tests random spoken digits as a liveness check that needs no camera, no app and no movement.

*Simu* is Swahili for phone. **Interactive results:** [https://mrlarry22.github.io/simu-voice-id/](https://mrlarry22.github.io/simu-voice-id/) (local file: [`docs/index.html`](docs/index.html)).

## What the test found

60 speakers, 960 real-caller trials and 27,840 stranger trials for each line condition.

| Line | Turned away: studio voice, studio pass mark | Turned away: phone voice, pass mark set on that line | Equal error rate, phone voice (95% interval) |
|---|---|---|---|
| Studio microphone (studio voice in every column) | 0.0% | 0.0% | 0.0% (0.0% to 0.1%) |
| Clear 2G call | 42% | 0.2% | 0.4% (0.2% to 0.7%) |
| 2G call, 5% of frames lost | 48% | 0.5% | 0.7% (0.3% to 1.0%) |
| 2G call, 10% lost | 56% | 1.6% | 1.4% (0.7% to 1.8%) |
| 2G call, voices nearby (10 dB) | 79% | 2.2% | 1.4% (1.1% to 1.9%) |
| 2G call, loud voices nearby (5 dB) | 94% | 13% | 4.3% (3.4% to 5.3%) |

1. **Setup matters more than the codec.** Moving a studio-tuned system onto a clear 2G call turns away 42% of real callers. Enrolling by phone and resetting the pass mark brings that to 0.2%. Enrolling by phone *without* resetting it is unsafe: strangers get in 7.3% of the time instead of about 1%.
2. **Voice match is not liveness.** A simulated loudspeaker replay passes the voice check 91% of the time.
3. **Six random digits stop that replay.** With two misheard digits forgiven, 0.11% of replays pass both checks, and 98% of real callers do. With none forgiven, only 63% of real callers pass.
4. **Errors are not shared equally.** With loud voices nearby, 23% of women and 11% of men are turned away. There are only 12 women, so this is a warning and not a measurement.

## What it does not show

- The voices are 60 people reading English digits. 52 list a European origin and 2 an African one. Kenyan callers, Swahili and local accents are untested.
- The GSM full-rate codec is real. Frame loss, background voices and the loudspeaker replay are simulated. No real calls were recorded.
- Each person was recorded on one day, so changes in a voice over time are not covered.
- Joining single recorded digits together, or cloning the voice, could beat random digits. Neither is tested. This is not an ISO/IEC 30107-3 evaluation.
- The digit recogniser is given the start and end of each digit. A live system has to find them.
- Some people cannot use a voice check. A real service needs an equal second route.

## How it works

| Step | Code |
|---|---|
| Join single digits into 6-digit utterances, split speakers into two halves with equal gender balance | `simuvoice/data.py` |
| 16 kHz to 8 kHz, GSM 06.10 full rate, bursty frame loss with concealment, babble, loudspeaker replay | `simuvoice/channel.py` |
| Speaker embedding: WeSpeaker ResNet34, cosine score | `simuvoice/embed.py` |
| Digit recogniser: 200-3600 Hz MFCCs and an RBF support vector machine | `simuvoice/digits.py` |
| Error rates and thresholds | `simuvoice/metrics.py` |

Pass marks and the digit recogniser are fitted on one half of the speakers and tested on the other, then the halves swap. Pass marks aim for 1% of strangers. Intervals come from resampling speakers.

## Run it

Needs Python 3.10+ and `ffmpeg` with `libgsm`. The full run takes about 25 minutes on two CPU cores.

```bash
pip install -r requirements.txt
python -m pytest -q tests

# about 1 GB of audio and a 26 MB model
curl -L -o AudioMNIST.tgz https://codeload.github.com/soerenab/AudioMNIST/tar.gz/refs/heads/master
curl -L -o speaker.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx

python scripts/run_experiment.py --tgz AudioMNIST.tgz --model speaker.onnx --work work
python scripts/evaluate.py --work work
python scripts/build_demo.py --work work
```

## Next steps

- Record consenting Kenyan speakers in English and Swahili over real calls, with ethics approval first.
- Test joined-up digits and cloned voices, and add a detector for replayed sound.
- Report error rates by gender, age, language and handset.

## Credits

- Voices: [AudioMNIST](https://github.com/soerenab/AudioMNIST), Becker et al., *Journal of the Franklin Institute*, 2023, doi:10.1016/j.jfranklin.2023.11.038 (MIT licence).
- Speaker model: [WeSpeaker](https://github.com/wenet-e2e/wespeaker) ResNet34-LM trained on VoxCeleb (CC BY 4.0), run with [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).
- The code, experiment and first draft of this text were made in December 2026 with an AI assistant (Claude).
