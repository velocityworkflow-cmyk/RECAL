"""Tray icon. Green = ready, orange = OBS not ready, grey = paused."""
import sys
import threading
import time
from pathlib import Path

import obsws_python as obs

_BASE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
LOGO = _BASE / "assets" / "recal.png"

COLORS = {"ready": "#2ecc71", "obs": "#f39c12", "paused": "#7f8c8d"}
TITLES = {"ready": "RECAL: listening", "obs": "RECAL: OBS or Replay Buffer not ready",
          "paused": "RECAL: paused"}


class State:
    paused = False
    quit = False


def start(state: State, params: dict):
    import pystray
    from PIL import Image, ImageDraw

    def image(color):
        img = Image.open(LOGO).convert("RGBA").resize((64, 64))
        ImageDraw.Draw(img).ellipse((36, 36, 63, 63), fill=color, outline="black", width=3)
        return img

    def toggle(icon, item):
        state.paused = not state.paused

    def stop(icon, item):
        state.quit = True

    menu = pystray.Menu(
        pystray.MenuItem("Pause", toggle, checked=lambda item: state.paused),
        pystray.MenuItem("Quit", stop))
    icon = pystray.Icon("recal", image(COLORS["obs"]), TITLES["obs"], menu)
    icon.run_detached()

    def obs_ready(client):
        return client.get_replay_buffer_status().output_active

    def watch():
        client, ready, checked, shown = None, False, 0.0, None
        while not state.quit:
            if time.monotonic() - checked > 5:
                try:
                    client = client or obs.ReqClient(**params)
                    ready = obs_ready(client)
                except Exception:
                    client, ready = None, False
                checked = time.monotonic()
            status = "paused" if state.paused else "ready" if ready else "obs"
            if status != shown:
                icon.icon, icon.title, shown = image(COLORS[status]), TITLES[status], status
            time.sleep(0.5)

    threading.Thread(target=watch, daemon=True).start()
    return icon
