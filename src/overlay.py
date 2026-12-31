"""Small "Recalled" popup, top right. Runs as its own process so audio never stalls."""
import subprocess
import math
import sys
import time
from pathlib import Path

DURATION_MS = 2000  # time on screen between the slides
IN_MS, OUT_MS = 600, 350
MARGIN, ALPHA = 12, 0.96
RED = "#e50909"
_BASE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
FONT_FILE = _BASE / "assets" / "Montserrat-Bold.ttf"


def ease_in_spring(t: float) -> float:
    """Critically damped spring, 0 -> 1: quick start, long soft landing."""
    k = 9.0
    return (1 - (1 + k * t) * math.exp(-k * t)) / (1 - (1 + k) * math.exp(-k))


def ease_out_cubic_in(t: float) -> float:
    return t ** 3


def animate(root, ms, frame, done):
    """Call frame(0..1) by elapsed time, so a late tick never slows the motion."""
    start = time.perf_counter()

    def tick():
        t = min(1.0, (time.perf_counter() - start) * 1000 / ms)
        frame(t)
        if t < 1.0:
            root.after(8, tick)
        else:
            done()

    tick()


def show(text: str = "Recalled"):
    """Fire and forget. A popup failure must never stop the listener."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, "--overlay", text]
        cwd = Path(sys.executable).resolve().parent
    else:
        cmd = [sys.executable, "-m", "src.overlay", text]
        cwd = Path(__file__).resolve().parents[1]
    try:
        subprocess.Popen(cmd, cwd=cwd, creationflags=flags)
    except OSError as e:
        print(f"Overlay failed: {e}")


def _window(text: str):
    import tkinter as tk

    user32 = None
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        user32.SetProcessDPIAware()
        ctypes.windll.winmm.timeBeginPeriod(1)        # default ~15 ms timer stutters
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        user32.GetParent.argtypes = [wintypes.HWND]
        user32.GetParent.restype = wintypes.HWND
        user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
        previous = user32.GetForegroundWindow()
        # FR_PRIVATE (0x10): loads the font for this process only
        ctypes.windll.gdi32.AddFontResourceExW(str(FONT_FILE), 0x10, 0)

    root = tk.Tk()
    root.withdraw()
    root.overrideredirect(True)
    root.configure(bg=RED)
    tk.Label(root, text=text, font=("Montserrat", 15, "bold"),   # Tk falls back if missing
             fg="white", bg=RED, padx=32, pady=14).pack()
    root.update_idletasks()
    screen = root.winfo_screenwidth()
    rest = screen - root.winfo_reqwidth() - MARGIN

    def place(progress):
        """0 = just off the right edge, 1 = resting position."""
        x = round(screen + (rest - screen) * progress)
        root.geometry(f"+{x}+{MARGIN}")
        root.attributes("-alpha", ALPHA * min(1.0, max(0.0, progress * 1.5)))

    place(0)
    root.attributes("-topmost", True)

    if user32:
        hwnd = user32.GetParent(root.winfo_id())
        # click-through, layered, no taskbar entry, never takes focus
        style = user32.GetWindowLongW(hwnd, -20)
        user32.SetWindowLongW(hwnd, -20, style | 0x20 | 0x80000 | 0x80 | 0x08000000)

    root.deiconify()
    if user32 and previous:
        root.update()
        user32.SetForegroundWindow(previous)          # hand focus back to the game

    def leave():
        animate(root, OUT_MS, lambda t: place(1 - ease_out_cubic_in(t)), root.destroy)

    animate(root, IN_MS, lambda t: place(ease_in_spring(t)),
            lambda: root.after(DURATION_MS, leave))
    root.mainloop()


if __name__ == "__main__":
    _window(" ".join(sys.argv[1:]) or "Recalled")
