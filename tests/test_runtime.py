import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.detector import WakeWordDetector
from src.obs_client import COOLDOWN, ERROR, INACTIVE, SAVED, ObsClient

ROOT = Path(__file__).resolve().parents[1]


class Fake:
    active, dead, saves = True, False, 0

    def __init__(self, **_):
        self.dead = False

    def get_replay_buffer_status(self):
        if self.dead:
            raise ConnectionError("socket closed")
        return SimpleNamespace(output_active=Fake.active)

    def save_replay_buffer(self):
        Fake.saves += 1

    def disconnect(self):
        pass


class RuntimeTests(unittest.TestCase):
    def test_runtime_never_imports_torch(self):
        code = ("import sys, src.main, setup_wizard, train.record_samples;"
                "sys.exit(any(m in sys.modules for m in ('torch', 'torchaudio')))")
        self.assertEqual(subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode, 0)

    def test_smoothing(self):
        det = WakeWordDetector.__new__(WakeWordDetector)
        det.threshold, det.consecutive_hits = 0.85, 2
        det.reset()
        fired = [det.update(s) for s in (0.9, 0.1, 0.9, 0.9, 0.9, 0.1, 0.9, 0.9)]
        self.assertEqual(fired, [False, False, False, True, False, False, False, True])

    def test_cooldown_inactive_and_reconnect(self):
        now = [0.0]
        Fake.active, Fake.saves = True, 0
        client = ObsClient(client_factory=Fake, clock=lambda: now[0])
        self.assertEqual(client.save_replay(), SAVED)
        self.assertEqual(client.save_replay(), COOLDOWN)
        now[0] = 10
        client._client.dead = True             # OBS restarted
        self.assertEqual(client.save_replay(), SAVED)
        self.assertEqual(Fake.saves, 2)
        now[0], Fake.active = 20, False
        self.assertEqual(client.save_replay(), INACTIVE)

    def test_obs_down(self):
        def refuse(**_):
            raise ConnectionRefusedError()
        self.assertEqual(ObsClient(client_factory=refuse).save_replay(), ERROR)


if __name__ == "__main__":
    unittest.main()
