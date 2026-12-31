<p align="center"><img src="assets/recal.png" alt="RECAL logo" width="160"></p>

<h1 align="center">RECAL</h1>

<p align="center"><b>Real-time Event Capture via Audio Listening</b><br>
Say <b>"recall that"</b> and OBS saves your Replay Buffer.</p>

RECAL is a voice-triggered replay clipper for [OBS Studio](https://obsproject.com/). A small wake-word model, trained on your own voice, runs on one CPU thread, so the GPU stays free for your game and encoder. Audio is processed locally.

## Features

- **Personal wake-word model** (DS-CNN, about 47K parameters, ONNX Runtime)
- **Offline speech check** with [Vosk](https://alphacephei.com/vosk/) to reject false triggers
- **Tray icon** showing ready, OBS not ready or paused
- **Popup and sound cue** when a clip is saved
- **Clip sorting** into a folder per game

## How it works

```mermaid
flowchart LR
    A[Microphone] --> B[1.5 s ring buffer]
    B -->|every 200 ms| C[40-band log-mel]
    C --> D[DS-CNN on CPU]
    D -->|2 hits over threshold| E[Vosk speech check]
    E -->|phrase confirmed| F[OBS SaveReplayBuffer]
```

## Requirements

- Python 3.10+
- OBS Studio 28+
- Windows. Clip sorting and sound cues are Windows only; Linux is untested and needs PortAudio (`sudo apt install libportaudio2`).

## Quick start

No trained model is included: you record your voice and train one.

### 1. Install

```bash
git clone https://github.com/velocityworkflow-cmyk/RECAL.git
cd recal
python -m venv .venv
.venv\Scripts\activate                # Linux: source .venv/bin/activate
pip install -r requirements-train.txt
```

`requirements.txt` alone is enough to run an already trained model. For a smaller CPU-only PyTorch, first run:

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### 2. Set up OBS

1. **Tools → WebSocket Server Settings**: enable the server and note the port and password.
2. **Settings → Output → Replay Buffer**: enable it and set the length (30–60 s is typical).
3. Click **Start Replay Buffer** each session.

Then pick your microphone and test the connection:

```bash
python setup_wizard.py
```

### 3. Record samples

```bash
python -m train.record_samples                  # guided: 50 positives, then negatives
python -m train.record_samples --only positive
python -m train.record_samples --import-negatives path/to/wavs
```

Use the mic and position you play with. Record near-misses ("recall", "that", "we call that"), since they cause most false triggers. More negative speech helps more than more positives.

### 4. Train

```bash
python -m train.train_wakeword
```

This takes minutes on a CPU. It writes `models/recall_that.onnx`, checks it against PyTorch, then replays held-out audio through the detector and prints detections and false triggers per threshold. Set `detection.threshold` from that table.

### 5. Calibrate and run

```bash
python -m src.main --test-mic    # live score bar, never triggers OBS
python -m src.main               # live
```

The first run downloads the Vosk model, so it needs an internet connection.

On Windows, double-click `RECAL_Launcher.vbs` to run without a console. Output goes to `recal.log`. To start it with Windows, put a shortcut to the launcher in `shell:startup`.

## Configuration

`setup_wizard.py` creates `config.yaml` from [`config.example.yaml`](config.example.yaml).

| Key | Default | Meaning |
|---|---|---|
| `detection.threshold` | `0.85` | Minimum model score |
| `detection.consecutive_hits` | `2` | Windows in a row needed to fire |
| `detection.min_rms` | `0.003` | Quieter audio is skipped |
| `verify.enabled` | `true` | Confirm the phrase with speech-to-text |
| `clips.folder` | `""` | Destination for sorted clips; empty leaves them in place |
| `clips.games` | `{}` | Map of exe name to folder name |
| `obs.cooldown_seconds` | `4.0` | Minimum gap between saves |

The `OBS_WEBSOCKET_PASSWORD` environment variable overrides `obs.password`. Otherwise the password is stored in plain text in `config.yaml`, which Git ignores.

### Using a different phrase

Record with `--phrase "clip it"` and a new `--data-dir`, train with the same `--data-dir` and a new `--output`, then point `model.path` at it. The speech check is fixed to "recall that", so either set `verify.enabled: false` or edit `PHRASE` and `GRAMMAR` in `src/verify.py`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| False triggers | Record that sound as a negative and retrain, raise `threshold`, or set `consecutive_hits: 3` |
| Misses the phrase | Watch the peak score in `--test-mic`, lower `threshold`, record more varied positives |
| "Rejected by speech check" on a real phrase | Speak the phrase clearly, or set `verify.enabled: false` |
| Quiet voice ignored | Lower `detection.min_rms` |
| "Replay Buffer is not running" | Click **Start Replay Buffer** in OBS |

## Design trade-offs

- **Trained on your voice.** About 50 clips give a personal detector that will not work well for other people.
- **Latency** is about a second after the phrase. The Replay Buffer already holds the past, so the moment is not lost.
- **Per-window normalisation** makes volume matter little but amplifies faint noise, hence the RMS gate.
- **It hears only the mic.** Friends on your headphones can't trigger it; speakers can.
- **Small validation sets mislead.** With 10 held-out positives, one miss is 10 points. Trust a week of real use over the table.

## Project layout

| Path | Contents |
|---|---|
| `src/` | Runtime: capture, features, detector, OBS client, tray, popup |
| `train/` | Recorder, model, training and ONNX export |
| `tests/` | Unit tests |
| `setup_wizard.py` | Microphone and OBS setup |

## Tests

```bash
python -m unittest
python -m src.features
```

## Credits

The popup uses [Montserrat](https://github.com/JulietaUla/Montserrat), under the [SIL Open Font License](assets/OFL.txt).
