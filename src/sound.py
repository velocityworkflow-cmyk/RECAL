"""Sound cues: Kiraboshi = saved, low beeps = failed."""
import io
import struct
import threading
import wave

RATE = 44_100
AMPLITUDE = 6000  # out of 32767

# (Hz, ms); 0 Hz is a rest
KIRABOSHI = [(1319, 60), (0, 30), (1568, 60), (0, 30), (2093, 140)]
FAILED = [(330, 180), (0, 30), (220, 300)]


def render(notes) -> bytes:
    """Square-wave notes with linear fade, as an in-memory WAV."""
    samples = []
    for freq, ms in notes:
        length = ms * RATE // 1000
        for k in range(length):
            level = AMPLITUDE * (length - k) // length if freq else 0
            samples.append(level if (k * freq * 2 // RATE) & 1 else -level)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return out.getvalue()


def play(ok: bool):
    def work():
        try:
            import winsound
            winsound.PlaySound(render(KIRABOSHI if ok else FAILED), winsound.SND_MEMORY)
        except (ImportError, RuntimeError):
            pass

    threading.Thread(target=work, daemon=True).start()
