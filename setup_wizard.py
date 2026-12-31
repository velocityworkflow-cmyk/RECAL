"""Interactive setup: pick a mic, test OBS, write config.yaml."""
from getpass import getpass
from pathlib import Path
import sys

import numpy as np
import yaml

from src.audio_stream import list_input_devices, record
from src.obs_client import ObsClient

ROOT = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)


def ask(prompt, default):
    return input(f"{prompt} [{default}]: ").strip() or default


def pick_microphone():
    devices = list_input_devices()
    if not devices:
        raise SystemExit("No input devices found.")
    for i, name, api in devices:
        print(f"  {i:3d}  {name}  ({api})")
    valid = {i: name for i, name, _ in devices}
    while True:
        raw = input("Microphone index: ").strip()
        if not raw.isdigit() or int(raw) not in valid:
            print("Pick an index from the list.")
            continue
        index = int(raw)
        input("Press Enter, then talk for 3 seconds...")
        try:
            audio = record(3.0, index)
        except Exception as e:
            print(f"Could not record from that device: {e}")
            continue
        rms, peak = float(np.std(audio)), float(np.abs(audio).max())
        print(f"Level: rms {rms:.4f}, peak {peak:.2f}")
        if rms < 0.003:
            print("Very quiet. Check mute, gain and the chosen device.")
        if peak > 0.99:
            print("Clipping. Lower the mic gain.")
        if ask("Use this mic? (y/n)", "y").lower().startswith("y"):
            return index, valid[index]


def configure_obs(current):
    while True:
        host = ask("OBS WebSocket host", current["host"])
        port = ask("OBS WebSocket port", current["port"])
        password = getpass("OBS WebSocket password (blank = keep current): ") or current["password"]
        if not str(port).isdigit():
            print("Port must be a number.")
            continue
        current.update(host=host, port=int(port), password=password)
        client = ObsClient(host, port, password)
        try:
            active = client.replay_active()
            print("OBS connection OK.")
            if not active:
                print("Note: Replay Buffer is not running. Start it in OBS before playing.")
            return current
        except Exception as e:
            print(f"OBS test failed: {e}")
        finally:
            client.close()
        if not ask("Retry? (n saves these settings anyway)", "y").lower().startswith("y"):
            return current


def main():
    target = ROOT / "config.yaml"
    example = ROOT / "config.example.yaml"
    if not example.exists():
        example = Path(getattr(sys, "_MEIPASS", ROOT)) / "config.example.yaml"
    source = target if target.exists() else example
    cfg = yaml.safe_load(source.read_text(encoding="utf-8"))
    index, name = pick_microphone()
    cfg["audio"].update(device_index=index, device_name=name)
    cfg["obs"] = configure_obs(cfg["obs"])
    target.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"Saved {target}. The OBS password is stored in plain text; the file is gitignored.")


if __name__ == "__main__":
    main()
