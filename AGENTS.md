# AGENTS.md — RECAL

**RECAL** (Real-time Event Capture via Audio Listening) is a CPU-only, voice-triggered replay clipper for OBS Studio, using a custom Depthwise-Separable CNN exported to ONNX.

## Hard rules
1. **Runtime/training split.** Never import `torch` or `torchaudio` in `src/` or `setup_wizard.py`. Runtime uses `numpy`, `scipy`, `onnxruntime` (`CPUExecutionProvider`, 1 thread). `tests/test_runtime.py` enforces the import ban.
2. **One feature extractor.** Training and inference both call `src/features.py`: 16 kHz mono, 24,000-sample window, 40 mels (20–8000 Hz), `n_fft=512`, `win_length=400`, `hop_length=160`, centered with **zero** padding of `n_fft//2`, per-mel-bin CMVN → `(1, 1, 40, 151)`. Changing any of this invalidates every trained model.
3. **No user data in git.** Mic index, OBS password and local paths live in `config.yaml` (gitignored), written by `setup_wizard.py`. Never log the password.

## Behaviour defaults (`config.example.yaml`)
Inference every 200 ms, threshold 0.85, 2 consecutive hits, RMS gate 0.003, cooldown 4.0 s.

## Commands
- Test: `python -m unittest` and `python -m src.features`
- Record: `python -m train.record_samples`
- Train: `python -m train.train_wakeword`
- Calibrate: `python -m src.main --test-mic`
- Run: `python -m src.main`

A change is done when the tests pass. Changes to `train/` must also pass the PyTorch/ONNX parity check.

## Key files
- `src/features.py`: NumPy log-mel + CMVN.
- `src/audio_stream.py`: ring-buffer capture, native-rate fallback with resampling.
- `src/detector.py`: ONNX Runtime wrapper, RMS gate, consecutive-hit smoothing.
- `src/obs_client.py`: `SaveReplayBuffer`, cooldown, reconnect.
- `src/config.py`, `src/main.py`: config loading; listener and `--test-mic`.
- `train/`: recorder, WAV helpers, model (~47K params), training and export.
