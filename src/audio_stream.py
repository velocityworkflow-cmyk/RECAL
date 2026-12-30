"""16 kHz mono capture with a ring buffer.

Some devices (often WASAPI) refuse 16 kHz. In that case audio is captured at the
device's native rate and each full window is resampled, so no block-edge artifacts.
sounddevice is imported lazily so training works on machines without PortAudio.
"""
import threading
from math import gcd

import numpy as np
from scipy.signal import resample_poly

from .features import SAMPLE_RATE, STREAM_HOP_SAMPLES, WINDOW_SAMPLES, fix_length


class AudioStreamError(RuntimeError):
    pass


def list_input_devices() -> list[tuple[int, str, str]]:
    """[(index, name, host_api), ...]"""
    import sounddevice as sd

    apis = sd.query_hostapis()
    return [
        (i, d["name"], apis[d["hostapi"]]["name"])
        for i, d in enumerate(sd.query_devices())
        if d["max_input_channels"] > 0
    ]


def resolve_device(index, name):
    """Indices can shift after a reboot or replug, so prefer a matching name."""
    if index is None and name is None:
        return None
    devices = list_input_devices()
    if any(i == index and (name is None or n == name) for i, n, _ in devices):
        return index
    for i, n, _ in devices:
        if n == name:
            return i
    raise AudioStreamError(f"Microphone {name!r} (index {index}) not found. Run setup_wizard.py")


def open_params(device) -> tuple[int, int]:
    """Pick a (sample_rate, channels) pair the device accepts."""
    import sounddevice as sd

    info = sd.query_devices(device, "input")
    native = int(info["default_samplerate"])
    max_ch = int(info["max_input_channels"])
    for rate in (SAMPLE_RATE, native):
        for channels in dict.fromkeys((1, min(2, max_ch))):
            try:
                sd.check_input_settings(device=device, samplerate=rate, channels=channels, dtype="float32")
                return rate, channels
            except Exception:
                continue
    raise AudioStreamError(f"Cannot open input device {info['name']!r}")


def to_16k(audio: np.ndarray, rate: int) -> np.ndarray:
    if rate == SAMPLE_RATE:
        return audio
    g = gcd(SAMPLE_RATE, rate)
    return resample_poly(audio, SAMPLE_RATE // g, rate // g).astype(np.float32)


def record(seconds: float, device=None) -> np.ndarray:
    import sounddevice as sd

    rate, channels = open_params(device)
    data = sd.rec(int(seconds * rate), samplerate=rate, channels=channels,
                  dtype="float32", device=device)
    sd.wait()
    return to_16k(data.mean(axis=1), rate)


class AudioStream:
    def __init__(self, device=None):
        self.device = device
        self._cond = threading.Condition()
        self._new = 0
        self._filled = 0

    def __enter__(self):
        import sounddevice as sd

        self.rate, channels = open_params(self.device)
        self._buf = np.zeros(int(self.rate * WINDOW_SAMPLES / SAMPLE_RATE), dtype=np.float32)
        self._stream = sd.InputStream(
            samplerate=self.rate, channels=channels, dtype="float32", device=self.device,
            blocksize=self.rate // 50, callback=self._callback,
        )
        self._stream.start()
        return self

    def __exit__(self, *exc):
        self._stream.close()

    def _callback(self, indata, frames, time_info, status):
        mono = indata.mean(axis=1)[-len(self._buf):]
        n = len(mono)
        with self._cond:
            self._buf[:-n] = self._buf[n:]
            self._buf[-n:] = mono
            self._new += n
            self._filled += n
            self._cond.notify()

    def windows(self, hop: int = STREAM_HOP_SAMPLES):
        """Yield the latest 24,000-sample window every `hop` 16 kHz samples.

        If inference falls behind, stale windows are dropped instead of queued.
        """
        native_hop = hop * self.rate // SAMPLE_RATE
        while True:
            with self._cond:
                ready = self._cond.wait_for(
                    lambda: self._new >= native_hop and self._filled >= len(self._buf), timeout=3.0
                )
                if not ready:
                    raise AudioStreamError("No audio from microphone (unplugged?)")
                self._new = 0
                snapshot = self._buf.copy()
            yield fix_length(to_16k(snapshot, self.rate))
