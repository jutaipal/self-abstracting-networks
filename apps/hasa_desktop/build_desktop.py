"""Cross-platform Standalone Build & Smoke-Test Driver for H-ASA Desktop (Windows & macOS)."""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = Path(__file__).resolve().parent / "hasa_desktop.spec"
DIST_DIR = REPO_ROOT / "dist"


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def main() -> int:
    system = platform.system()
    arch = platform.machine().lower()
    print(f"Building H-ASA Desktop for {system} ({arch})...")

    _run([
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean",
        "--distpath", str(DIST_DIR),
        "--workpath", str(REPO_ROOT / "build" / "hasa_desktop"),
        str(SPEC_PATH),
    ])

    if system == "Windows":
        exe_path = DIST_DIR / "HASA-Desktop.exe"
        if not exe_path.is_file():
            raise FileNotFoundError(f"Expected built executable at {exe_path}")
        _run([str(exe_path), "--smoke-test"])
        zip_path = DIST_DIR / f"HASA-Desktop-Windows-{arch}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(exe_path, arcname="HASA-Desktop.exe")
        print(f"Built & verified Windows artifact: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
        return 0

    if system == "Darwin":
        app_path = DIST_DIR / "HASA-Desktop.app"
        bin_path = app_path / "Contents" / "MacOS" / "HASA-Desktop"
        if not bin_path.is_file():
            raise FileNotFoundError(f"Expected macOS bundle binary at {bin_path}")
        _run([str(bin_path), "--smoke-test"])
        dmg_path = DIST_DIR / f"HASA-Desktop-macOS-{arch}.dmg"
        if dmg_path.exists():
            dmg_path.unlink()
        try:
            _run([
                "hdiutil", "create", "-volname", "H-ASA Desktop",
                "-srcfolder", str(app_path), "-ov", "-format", "UDZO", str(dmg_path),
            ])
            print(f"Built & verified macOS DMG: {dmg_path} ({dmg_path.stat().st_size / 1e6:.1f} MB)")
        except Exception as exc:
            print(f"hdiutil warning ({exc}); creating zip archive fallback")
            zip_path = DIST_DIR / f"HASA-Desktop-macOS-{arch}.zip"
            shutil.make_archive(str(zip_path.with_suffix("")), "zip", str(DIST_DIR), "HASA-Desktop.app")
        return 0

    # Linux native binary (for local testing)
    bin_path = DIST_DIR / "HASA-Desktop"
    if not bin_path.is_file():
        raise FileNotFoundError(f"Expected Linux binary at {bin_path}")
    _run([str(bin_path), "--smoke-test"])
    print(f"Built & verified Linux binary: {bin_path} ({bin_path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
