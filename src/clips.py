"""Move each saved clip into <clips folder>/<game>/."""
import ctypes
import os
import re
import shutil
import threading
import time
from pathlib import Path, PureWindowsPath

import obsws_python as obs

NOT_GAMES = {"explorer", "cmd", "windowsterminal", "obs64", "discord", "chrome", "msedge", "firefox"}


def foreground_game(names: dict) -> str:
    exe = ""
    try:
        from ctypes import wintypes as w

        user32, kernel32 = ctypes.WinDLL("user32"), ctypes.WinDLL("kernel32")
        user32.GetForegroundWindow.restype = w.HWND
        user32.GetWindowThreadProcessId.argtypes = [w.HWND, ctypes.POINTER(w.DWORD)]
        kernel32.OpenProcess.restype = w.HANDLE
        kernel32.QueryFullProcessImageNameW.argtypes = [w.HANDLE, w.DWORD, w.LPWSTR, ctypes.POINTER(w.DWORD)]
        kernel32.CloseHandle.argtypes = [w.HANDLE]
        pid = w.DWORD()
        user32.GetWindowThreadProcessId(user32.GetForegroundWindow(), ctypes.byref(pid))
        handle = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
        if handle:
            buf, size = ctypes.create_unicode_buffer(1024), w.DWORD(1024)
            if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                exe = PureWindowsPath(buf.value).stem
            kernel32.CloseHandle(handle)
    except (AttributeError, OSError):
        pass
    return folder_name(exe, names)


def folder_name(exe: str, names: dict) -> str:
    for key, value in (names or {}).items():
        if str(key).lower() == exe.lower():
            exe = str(value)
            break
    else:
        if not exe or exe.lower() in NOT_GAMES:
            return "Other"
    return re.sub(r'[<>:"/\\|?*]', "_", exe).strip(" .") or "Other"


def free_name(folder: Path, game: str, suffix: str) -> Path:
    stem = f"{game}_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
    path, n = folder / f"{stem}{suffix}", 2
    while path.exists():
        path, n = folder / f"{stem}_{n}{suffix}", n + 1
    return path


def last_clip(client) -> str:
    try:
        return client.get_last_replay_buffer_replay().saved_replay_path
    except Exception:  # nothing saved yet
        return ""


def move_when_saved(params: dict, previous: str, folder: str, game: str, wait: float = 30.0):
    """Runs in the background, on its own OBS connection, so listening never pauses."""
    def work():
        try:
            client = obs.ReqClient(**params)
            end = time.monotonic() + wait
            while time.monotonic() < end:
                path = last_clip(client)
                if path and path != previous and os.path.isfile(path):
                    target = Path(folder) / game
                    target.mkdir(parents=True, exist_ok=True)
                    shutil.move(path, free_name(target, game, Path(path).suffix))
                    print(f"Clip moved to {target}", flush=True)
                    break
                time.sleep(0.5)
            else:
                print("Clip saved, but it could not be moved (no file reported by OBS).", flush=True)
            client.disconnect()
        except Exception as e:
            print(f"Clip saved, but moving failed: {e}", flush=True)

    threading.Thread(target=work).start()
