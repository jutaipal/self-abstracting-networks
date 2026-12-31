#!/usr/bin/env python3
"""One-command PyInstaller builder for HYPERTONE DESKTOP (macOS .app & Windows .exe)."""
from __future__ import annotations

import os
import platform
import subprocess
import sys

DESKTOP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(DESKTOP_DIR))
SEP = ";" if platform.system() == "Windows" else ":"

ASSETS = [
    (os.path.join(REPO_ROOT, "signed_recursive_autoseed", "hypertone_studio_server.py"), "signed_recursive_autoseed"),
    (os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "autoseed_manifold_instrument", "graph_discovered_style_pots.json"), "signed_recursive_autoseed/results/autoseed_manifold_instrument"),
    (os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "autoseed_manifold_instrument", "autoseed_codec_tables.json"), "signed_recursive_autoseed/results/autoseed_manifold_instrument"),
    (os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "autoseed_manifold_instrument", "manifold_nonorthogonality_and_sfx_audit.json"), "signed_recursive_autoseed/results/autoseed_manifold_instrument"),
    (os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "autoseed_manifold_instrument", "live_vector_audit.json"), "signed_recursive_autoseed/results/autoseed_manifold_instrument"),
]


def main():
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--name", "HYPERTONE",
        "--distpath", os.path.join(DESKTOP_DIR, "dist"),
        "--workpath", os.path.join(DESKTOP_DIR, "build"),
        "--specpath", os.path.join(DESKTOP_DIR, "build"),
    ]
    if platform.system() == "Windows":
        cmd.append("--onefile")
    # Explicit hidden imports & submodule collection so frozen .app/.exe works reliably across Python 3.11–3.14+
    for hi in ("scipy.signal", "soundfile", "mido", "mido.backends.rtmidi", "sounddevice", "webview"):
        cmd.extend(["--hidden-import", hi])
    cmd.extend(["--collect-submodules", "webview", "--collect-binaries", "soundfile"])
    for src, dst in ASSETS:
        cmd.extend(["--add-data", f"{src}{SEP}{dst}"])
    cmd.append(os.path.join(DESKTOP_DIR, "hypertone_desktop.py"))
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
