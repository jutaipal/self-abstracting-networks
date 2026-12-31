# H-ASA Desktop — Standalone Cross-Platform GUI (Windows & macOS)

A lightweight, zero-heavy-dependency desktop workbench for **Self-Abstracting Networks (`SANSession`, `MulticlassSAN`, and `HASAOrchestrator`)** built strictly over the public `san` API. Supports **both local execution** and **connecting to external compute** (GPU workstation, cloud VM, or HPC cluster).

## Run from Source (Local or External Compute)
Requires only Python 3.10+ and `numpy` (optional `pywebview` for a native desktop window; falls back automatically to the system browser on `127.0.0.1` with a built-in **Quit App** shutdown control):

```bash
# Desktop GUI (runs locally by default, or switch to External Compute in the top-left panel)
python -m apps.hasa_desktop

# Headless external compute server (run on your GPU workstation / cloud VM / HPC node)
# NOTE: GET / UI serving is disabled in --serve mode and X-HASA-Token is required on ALL routes.
python -m apps.hasa_desktop --serve --host 127.0.0.1 --port 8765
# Then tunnel securely from Windows/macOS:
#   ssh -L 8765:127.0.0.1:8765 user@gpu-server
# And paste URL http://127.0.0.1:8765 + printed X-HASA-Token into H-ASA Desktop!

# Headless end-to-end smoke test (verifies BOTH local & hardened external compute proxy)
python -m apps.hasa_desktop --smoke-test
```

## Build Standalone Executables
- **Windows (`onedir` bundle + `.zip`):**
  ```powershell
  pip install numpy pywebview pyinstaller
  python apps/hasa_desktop/build_desktop.py
  # Output: dist/HASA-Desktop/HASA-Desktop.exe & dist/HASA-Desktop-Windows-amd64.zip
  ```
- **macOS (`.app` + `.dmg`):**
  ```bash
  pip install numpy pywebview pyinstaller
  python3 apps/hasa_desktop/build_desktop.py
  # Output: dist/HASA-Desktop.app & dist/HASA-Desktop-macOS-arm64.dmg
  ```

> **Note on Unsigned RC Artifacts:** Automated CI builds on `windows-latest` and `macos-latest` (`.github/workflows/build-hasa-desktop.yml`) are currently unsigned release candidates. On macOS, if Gatekeeper quarantines a downloaded `.dmg`/`.app`, run `xattr -dr com.apple.quarantine /Applications/HASA-Desktop.app` (or right-click → Open). On Windows, extract the entire `HASA-Desktop/` folder from the `.zip` before running `HASA-Desktop.exe`. Native startup diagnostics are logged to `~/.hasa_desktop/launcher.log`.
