"""Load config.yaml."""
import copy
import os
from pathlib import Path

import yaml

DEFAULTS = {
    "audio": {"device_index": None, "device_name": None},
    "model": {"path": "models/recall_that.onnx"},
    "detection": {"threshold": 0.85, "consecutive_hits": 2, "min_rms": 0.003},
    "verify": {"enabled": True, "model": "vosk-model-small-en-us-0.15"},
    "clips": {"folder": "", "games": {}},
    "obs": {"host": "localhost", "port": 4455, "password": "", "cooldown_seconds": 4.0},
}


def load_config(path="config.yaml") -> dict:
    path = Path(path).resolve()
    if not path.is_file():
        raise SystemExit(f"Config not found: {path}\nRun: python setup_wizard.py")
    user = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = copy.deepcopy(DEFAULTS)
    for section, values in user.items():
        if section not in cfg or not isinstance(values, dict):
            raise SystemExit(f"Unknown or malformed config section: {section!r}")
        unknown = set(values) - set(cfg[section])
        if unknown:
            raise SystemExit(f"Unknown keys in {section!r}: {sorted(unknown)}")
        cfg[section].update(values)
    det = cfg["detection"]
    if not 0.0 < det["threshold"] < 1.0:
        raise SystemExit("detection.threshold must be between 0 and 1")
    if det["consecutive_hits"] < 1:
        raise SystemExit("detection.consecutive_hits must be >= 1")
    cfg["model"]["path"] = str((path.parent / cfg["model"]["path"]).resolve())
    cfg["obs"]["password"] = os.environ.get(
        "OBS_WEBSOCKET_PASSWORD", str(cfg["obs"]["password"] or "")
    )
    return cfg
