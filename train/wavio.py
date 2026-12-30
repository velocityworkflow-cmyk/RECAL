"""WAV helpers for training. Always returns float32 mono at 16 kHz."""
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from src.audio_stream import to_16k
from src.features import SAMPLE_RATE


def load_wav(path) -> np.ndarray:
    rate, data = wavfile.read(path)
    if data.dtype == np.uint8:
        data = (data.astype(np.float32) - 128) / 128
    elif np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float32) / (np.iinfo(data.dtype).max + 1)
    data = data.astype(np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    return to_16k(data, rate)


def save_wav(path, audio: np.ndarray):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, SAMPLE_RATE, (np.clip(audio, -1, 1) * 32767).astype(np.int16))
