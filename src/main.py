"""Live listener.  python -m src.main [--config config.yaml] [--test-mic]"""
import os

# The mel matmul is tiny; stop BLAS from spinning up a thread per core.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import sys
import time

import numpy as np

from . import overlay, sound, tray
from .clips import foreground_game, move_when_saved
from .audio_stream import AudioStream, AudioStreamError, resolve_device
from .config import load_config
from .detector import WakeWordDetector
from .features import STREAM_HOP_SAMPLES
from .obs_client import COOLDOWN, ERROR, INACTIVE, SAVED, ObsClient
from .verify import PhraseVerifier


def bar(score: float, threshold: float, width: int = 40) -> str:
    cells = ["#" if i < round(score * width) else "-" for i in range(width)]
    cells[min(width - 1, int(threshold * width))] = "|"
    return "".join(cells)


def report(result: str, obs_client: ObsClient):
    stamp = time.strftime("%H:%M:%S")
    message = {
        SAVED: "Replay saved",
        COOLDOWN: "Ignored (cooldown)",
        INACTIVE: "Replay Buffer is not running. Click 'Start Replay Buffer' in OBS",
        ERROR: f"OBS error: {obs_client.last_error}",
    }[result]
    print(f"[{stamp}] {message}")


EXTRA_WINDOWS = 2    # wait about 0.4 s more so the end of "that" is captured


def listen(cfg, detector, obs_client, verifier, test_mic: bool, state):
    device = resolve_device(cfg["audio"]["device_index"], cfg["audio"]["device_name"])
    peak = 0.0
    first, waited = None, 0      # audio held while waiting to verify
    with AudioStream(device) as stream:
        print(f"Listening at {stream.rate} Hz. Ctrl+C to stop.")
        for window in stream.windows():
            if state.quit:
                return
            if state.paused:
                detector.reset()
                first = None
                continue
            score, fired = detector.process(window)
            if test_mic:
                peak = max(peak * 0.95, score)
                print(f"\r[{bar(score, detector.threshold)}] {score:.2f} peak {peak:.2f}", end="", flush=True)

            if verifier is None:
                audio = window if fired else None
            elif first is not None:
                waited += 1
                audio = None
                if waited == EXTRA_WINDOWS:
                    audio = np.concatenate([first, window[-EXTRA_WINDOWS * STREAM_HOP_SAMPLES:]])
                    first = None
            else:
                audio = None
                if fired:
                    first, waited = window.copy(), 0
            if audio is None:
                continue

            if verifier and not verifier.confirm(audio):
                print(f"\nRejected by speech check (heard: {verifier.heard!r})")
            elif test_mic:
                print("  <- WOULD TRIGGER")
            else:
                game = foreground_game(cfg["clips"]["games"])
                result = obs_client.save_replay()
                report(result, obs_client)
                if result != COOLDOWN:
                    sound.play(result == SAVED)
                if result == SAVED:
                    overlay.show()
                    if cfg["clips"]["folder"]:
                        move_when_saved(obs_client.params, obs_client.previous_clip,
                                        cfg["clips"]["folder"], game)


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--overlay":
        overlay._window(" ".join(sys.argv[2:]) or "Recalled")
        return
    if sys.stdout is None:      # started with pythonw: no console, so log to a file
        sys.stdout = sys.stderr = open("recal.log", "a", encoding="utf-8", buffering=1)
    parser = argparse.ArgumentParser(description="RECAL voice-triggered replay clipper")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--test-mic", action="store_true", help="show scores, never trigger OBS")
    args = parser.parse_args()

    cfg = load_config(args.config)
    try:
        detector = WakeWordDetector(cfg["model"]["path"], **cfg["detection"])
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(str(e))

    verifier = None
    if cfg["verify"]["enabled"]:
        verifier = PhraseVerifier(cfg["verify"]["model"])
        print("Speech check ready.")

    obs_client = None
    if not args.test_mic:
        o = cfg["obs"]
        obs_client = ObsClient(o["host"], o["port"], o["password"], o["cooldown_seconds"])
        try:
            if not obs_client.replay_active():
                print("Connected to OBS, but the Replay Buffer is not running.")
            else:
                print("Connected to OBS, Replay Buffer running.")
        except Exception as e:
            print(f"OBS not reachable yet ({e}). Will retry on detection.")

    state = tray.State()
    icon = None if args.test_mic else tray.start(state, obs_client.params)

    try:
        while not state.quit:
            try:
                listen(cfg, detector, obs_client, verifier, args.test_mic, state)
            except Exception as e:
                import sounddevice as sd

                if not isinstance(e, (AudioStreamError, sd.PortAudioError)):
                    raise
                print(f"\nAudio problem: {e}. Retrying in 3 s...")
                time.sleep(3)
                detector.reset()
                sd._terminate()      # PortAudio only rescans devices on re-init
                sd._initialize()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        state.quit = True
        if icon:
            icon.stop()
        if obs_client:
            obs_client.close()


if __name__ == "__main__":
    main()
