"""Record training data.  python -m train.record_samples [--phrase "recall that"]"""
import argparse
import time
from pathlib import Path

import numpy as np

from src.audio_stream import record, resolve_device
from src.config import load_config
from train.wavio import load_wav, save_wav

POSITIVE_SECONDS = 2.0
CHUNK_SECONDS = 10

NEGATIVE_CATEGORIES = {
    "room": "Stay quiet: fans, room noise",
    "keyboard": "Type and hammer your keys as you do in game",
    "mouse": "Click and drag the mouse",
    "comms": "Talk as you would in voice chat. Do NOT say the wake phrase",
    "nearmiss": "Say similar phrases and fragments of the wake phrase, never the full phrase",
    "gameaudio": "Play a game through your speakers (skip if you use headphones)",
}


def record_positives(folder: Path, phrase: str, target: int, device):
    have = len(list(folder.glob("*.wav")))
    print(f"\nPositives: {have}/{target}. Vary your tone, speed, volume and distance.")
    last = None
    while have < target:
        cmd = input(f"[{have + 1}/{target}] Enter = record, r = delete last, q = stop: ").strip().lower()
        if cmd == "q":
            break
        if cmd == "r":
            if last and last.exists():
                last.unlink()
                have -= 1
                last = None
            continue
        time.sleep(0.15)  # keep the Enter keypress out of the clip
        print(f'  Say "{phrase}" now...')
        audio = record(POSITIVE_SECONDS, device)
        peak = np.abs(audio).max()
        if peak < 0.03:
            print("  Too quiet, not saved.")
            continue
        if peak > 0.99:
            print("  Clipped, not saved. Lower the gain or move back.")
            continue
        last = folder / f"pos_{time.time_ns()}.wav"
        save_wav(last, audio)
        have += 1


def record_negatives(folder: Path, seconds: int, device):
    for name, instruction in NEGATIVE_CATEGORIES.items():
        cmd = input(f"\nNegative '{name}' ({seconds}s): {instruction}\nEnter = record, s = skip: ")
        if cmd.strip().lower() == "s":
            continue
        session = int(time.time())
        for i in range(max(1, seconds // CHUNK_SECONDS)):
            print(f"  recording chunk {i + 1}...")
            save_wav(folder / f"{name}_{session}_{i:03d}.wav", record(CHUNK_SECONDS, device))


def import_folder(source: Path, folder: Path):
    """Copy external .wav files in as negatives, converted to 16 kHz mono."""
    if not source.is_dir():
        raise SystemExit(f"Not a folder: {source}")
    count = 0
    for path in sorted(source.rglob("*.wav")):
        try:
            audio = load_wav(path)
        except Exception as e:
            print(f"  skipped {path.name}: {e}")
            continue
        relative = "_".join(path.relative_to(source).with_suffix("").parts)
        save_wav(folder / source.name / f"{relative}.wav", audio)
        count += 1
    print(f"Imported {count} files. Make sure none of them contain the wake phrase.")


def main():
    parser = argparse.ArgumentParser(description="Record RECAL training samples")
    parser.add_argument("--phrase", default="recall that")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--config", default="config.yaml", help="used for the mic if it exists")
    parser.add_argument("--positives", type=int, default=50)
    parser.add_argument("--negative-seconds", type=int, default=60, help="per category")
    parser.add_argument("--only", choices=["positive", "negative"])
    parser.add_argument("--import-negatives", type=Path, metavar="DIR")
    args = parser.parse_args()

    data = Path(args.data_dir)
    if args.import_negatives:
        import_folder(args.import_negatives, data / "negative")
        return

    device = None
    if Path(args.config).is_file():
        audio_cfg = load_config(args.config)["audio"]
        device = resolve_device(audio_cfg["device_index"], audio_cfg["device_name"])
    else:
        print("No config.yaml, using the default mic. Run setup_wizard.py to choose one.")

    try:
        if args.only != "negative":
            record_positives(data / "positive", args.phrase, args.positives, device)
        if args.only != "positive":
            record_negatives(data / "negative", args.negative_seconds, device)
    except KeyboardInterrupt:
        print("\nStopped. Saved clips are kept.")


if __name__ == "__main__":
    main()
