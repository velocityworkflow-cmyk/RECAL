"""Build standalone Windows (.zip) and Linux (.tar.gz) release bundles with PyInstaller."""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _data_sep() -> str:
    return ";" if sys.platform == "win32" else ":"


def _run_pyinstaller(entry: Path, name: str, icon: Path | None, extra_datas: list[tuple[Path, str]]):
    sep = _data_sep()
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--name",
        name,
        "--paths",
        str(ROOT),
        "--distpath",
        str(ROOT / "dist" / "bin"),
        "--workpath",
        str(ROOT / "build" / name),
        "--specpath",
        str(ROOT / "build"),
        "--collect-all",
        "vosk",
        "--hidden-import",
        "PIL._tkinter_finder",
    ]
    if sys.platform == "win32":
        cmd.extend(["--hidden-import", "pystray._win32"])
    else:
        cmd.extend(["--hidden-import", "pystray._xorg", "--hidden-import", "pystray._appindicator"])

    if icon and icon.is_file() and sys.platform == "win32":
        cmd.extend(["--icon", str(icon)])

    for src, dst in extra_datas:
        cmd.extend(["--add-data", f"{src}{sep}{dst}"])

    cmd.append(str(entry))
    subprocess.run(cmd, cwd=ROOT, check=True)


def build_bundle(version: str) -> Path:
    build_dir = ROOT / "build"
    dist_bin = ROOT / "dist" / "bin"
    build_dir.mkdir(parents=True, exist_ok=True)
    dist_bin.mkdir(parents=True, exist_ok=True)

    entry_main = build_dir / "recal_entry.py"
    entry_main.write_text(
        "from src.main import main\n\nif __name__ == '__main__':\n    main()\n",
        encoding="utf-8",
    )

    icon = ROOT / "assets" / "recal.ico"
    _run_pyinstaller(
        entry_main,
        "recal",
        icon,
        [(ROOT / "assets", "assets")],
    )
    _run_pyinstaller(
        ROOT / "setup_wizard.py",
        "recal-setup",
        icon,
        [(ROOT / "config.example.yaml", ".")],
    )

    os_label = "windows" if sys.platform == "win32" else "linux"
    arch = platform.machine().lower()
    if arch in ("x86_64", "amd64"):
        arch = "x64"
    elif arch in ("aarch64", "arm64"):
        arch = "arm64"

    bundle_name = f"recal-{version}-{os_label}-{arch}"
    stage = ROOT / "dist" / bundle_name
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    exe_suffix = ".exe" if sys.platform == "win32" else ""
    shutil.copy2(dist_bin / f"recal{exe_suffix}", stage / f"recal{exe_suffix}")
    shutil.copy2(dist_bin / f"recal-setup{exe_suffix}", stage / f"recal-setup{exe_suffix}")
    shutil.copy2(ROOT / "config.example.yaml", stage / "config.example.yaml")
    shutil.copy2(ROOT / "README.md", stage / "README.md")
    shutil.copy2(ROOT / "LICENSE", stage / "LICENSE")
    (stage / "models").mkdir()
    (stage / "models" / ".gitkeep").touch()

    if sys.platform == "win32":
        archive = ROOT / "dist" / f"{bundle_name}.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(stage.rglob("*")):
                zf.write(path, path.relative_to(stage.parent))
    else:
        archive = ROOT / "dist" / f"{bundle_name}.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            tf.add(stage, arcname=bundle_name)

    print(f"Created release archive: {archive}")
    return archive


def main():
    parser = argparse.ArgumentParser(description="Build RECAL release bundle")
    parser.add_argument("--version", default=os.environ.get("RECAL_VERSION", "dev"))
    args = parser.parse_args()
    build_bundle(args.version)


if __name__ == "__main__":
    main()
