# H-ASA Desktop — Standalone Cross-Platform GUI (Windows & macOS)

A lightweight, zero-heavy-dependency desktop workbench for **Self-Abstracting Networks (`SANSession`, `MulticlassSAN`, and `HASAOrchestrator`)** built strictly over the public `san` API. Supports **both local execution** and **connecting to external compute** (GPU workstation, cloud VM, or HPC cluster).

## Run from Source (Local or External Compute)
Requires only Python 3.10+ and `numpy` (optional `pywebview` for a native frameless desktop window; falls back automatically to the system browser on `127.0.0.1`):

```bash
# Desktop GUI (runs locally by default, or switch to External Compute in the top-left panel)
python -m apps.hasa_desktop

# Headless external compute server (run on your GPU workstation / cloud VM / HPC node)
python -m apps.hasa_desktop --serve --host 127.0.0.1 --port 8765
# Then tunnel securely from Windows/macOS:
#   ssh -L 8765:127.0.0.1:8765 user@gpu-server
# And paste URL http://127.0.0.1:8765 + printed X-HASA-Token into H-ASA Desktop!

# Headless end-to-end smoke test (verifies BOTH local & external compute proxy)
python -m apps.hasa_desktop --smoke-test
```

## Build Standalone Executables
- **Windows (`.exe` + `.zip`):**
  ```powershell
  pip install numpy pywebview pyinstaller
  python apps/hasa_desktop/build_desktop.py
  # Output: dist/HASA-Desktop.exe & dist/HASA-Desktop-Windows-amd64.zip
  ```
- **macOS (`.app` + `.dmg`):**
  ```bash
  pip install numpy pywebview pyinstaller
  python3 apps/hasa_desktop/build_desktop.py
  # Output: dist/HASA-Desktop.app & dist/HASA-Desktop-macOS-arm64.dmg
  ```

Automated native builds for both **Windows (`windows-latest`)** and **macOS (`macos-14`)** run via `.github/workflows/build-hasa-desktop.yml`.
