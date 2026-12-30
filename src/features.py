"""Log-Mel features shared by training and inference. This is the only copy.

Framing is centered: n_fft // 2 zeros are added on each side, so
24,000 samples give 1 + 24000 // 160 = 151 frames.
CMVN is per mel bin, across the time axis of one window.
"""
import numpy as np

SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 24_000  # 1.5 s
STREAM_HOP_SAMPLES = 3_200  # 200 ms
N_FFT = 512
WIN_LENGTH = 400  # 25 ms
HOP_LENGTH = 160  # 10 ms
N_MELS = 40
F_MIN = 20.0
F_MAX = 8_000.0
LOG_EPS = 1e-6
N_FRAMES = 1 + WINDOW_SAMPLES // HOP_LENGTH
INPUT_SHAPE = (1, 1, N_MELS, N_FRAMES)


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def _mel_filterbank() -> np.ndarray:
    freqs = np.linspace(0.0, SAMPLE_RATE / 2, N_FFT // 2 + 1)
    edges = _mel_to_hz(np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(F_MAX), N_MELS + 2))
    lower, center, upper = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rising = (freqs - lower) / (center - lower)
    falling = (upper - freqs) / (upper - center)
    return np.maximum(0.0, np.minimum(rising, falling))


def _window() -> np.ndarray:
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN_LENGTH) / WIN_LENGTH)
    pad = (N_FFT - WIN_LENGTH) // 2
    return np.pad(hann, (pad, N_FFT - WIN_LENGTH - pad))


_MEL = _mel_filterbank()
_WIN = _window()


def to_float(audio: np.ndarray) -> np.ndarray:
    """int16 PCM or float audio -> float64 in [-1, 1]."""
    audio = np.asarray(audio)
    if audio.dtype == np.int16:
        return audio.astype(np.float64) / 32768.0
    if not np.issubdtype(audio.dtype, np.floating):
        raise TypeError(f"expected int16 or float audio, got {audio.dtype}")
    return audio.astype(np.float64)


def fix_length(audio: np.ndarray, length: int = WINDOW_SAMPLES) -> np.ndarray:
    """Keep the most recent `length` samples, or left-pad with zeros."""
    if len(audio) >= length:
        return audio[-length:]
    return np.pad(audio, (length - len(audio), 0))


def log_mel(audio: np.ndarray) -> np.ndarray:
    x = to_float(audio)
    if x.shape != (WINDOW_SAMPLES,):
        raise ValueError(f"expected {WINDOW_SAMPLES} mono samples, got shape {x.shape}")
    x = np.pad(x, (N_FFT // 2, N_FFT // 2))
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP_LENGTH]
    power = np.abs(np.fft.rfft(frames * _WIN, axis=1)) ** 2
    mel = np.log(_MEL @ power.T + LOG_EPS)
    mel -= mel.mean(axis=1, keepdims=True)
    mel /= mel.std(axis=1, keepdims=True) + 1e-5
    return mel.astype(np.float32)[None, None]


if __name__ == "__main__":
    t = np.arange(WINDOW_SAMPLES) / SAMPLE_RATE
    dummy = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    out = log_mel(dummy)
    assert out.shape == (1, 1, 40, 151), out.shape
    assert out.dtype == np.float32 and np.isfinite(out).all()
    assert np.array_equal(out, log_mel(dummy))
    print(f"OK: {out.shape} {out.dtype}")
