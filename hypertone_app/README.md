# HYPERTONE — Unified Desktop (macOS / Windows) & Mobile (Android / iPhone) App Suite

One shared self-abstracted core (`core/hypertone_bundle.json`) and one unified touch+desktop frontend (`www/`) powering **every platform together**:

- **Shared Self-Abstracted Brain (`core/`):** 6-Pot Graph (`Q = 0.501`), 3-Level Dual Autoseed Codec (`2.586 b/note`), `LIVE!` vector (`88.3°`), calibrated $\Sigma^{-1}$ `RELAX` manifold projection, and our human `MYC-335` (`rs6983267`) DNA presets.
- **Native Desktop (`desktop/` — macOS + Windows + Linux):**
  - Runs `hypertone_desktop.py` inside a native OS window (`pywebview`) with **CoreAudio / WASAPI output device picker** (Ruark optical DAC, Mac headphone jack / planar magnetics, USB DAC), **native CoreMIDI / WinMM hardware keyboard**, full studio Python DSP, live `.mid`/`.wav`/`.mp3` ingestion (`U1..Un`), and `/api/state` sync with `METAPAINTER STUDIO MK.IV`.
  - Run directly from source on **macOS (`zsh`) / Linux** (recommended `.venv` — avoids missing `pip` or system Python conflicts):
    ```bash
    python3 -m venv .venv && source .venv/bin/activate
    python3 -m pip install -r hypertone_app/desktop/requirements-desktop.txt
    python3 hypertone_app/desktop/hypertone_desktop.py
    ```
  - On **Windows (PowerShell)**:
    ```powershell
    py -m venv .venv; .\.venv\Scripts\Activate.ps1
    py -m pip install -r hypertone_app/desktop/requirements-desktop.txt
    py hypertone_app/desktop/hypertone_desktop.py
    ```
  - Over **SSH to Ubuntu/Linux** (use local port forwarding, NOT `ssh -X`, so audio & Web MIDI run natively on your Mac/PC):
    ```bash
    ssh -L 8768:127.0.0.1:8768 user@linux-host
    python3 signed_recursive_autoseed/hypertone_studio_server.py --host 127.0.0.1 --port 8768
    # Open http://127.0.0.1:8768 in Chrome/Edge locally!
    ```
  - Package standalone `HYPERTONE.app` (macOS) or `HYPERTONE.exe` (Windows):
    ```bash
    python3 hypertone_app/desktop/build_desktop.py
    ```
- **Mobile (`mobile/` + `www/` — Android `.apk`, iPhone Xcode & Instant Offline PWA):**
  - **Instant iPhone & Android install (zero App Store wait):** Open `hypertone_app/www/index.html` over HTTPS (or your Nginx `/www`) and tap **Share → Add to Home Screen** (iPhone) or **Install App** (Android).
  - **Native Android `.apk` & iOS Xcode builds:** Run automatically via GitHub Actions (`.github/workflows/build-hypertone-apps.yml`) or locally via Capacitor:
    ```bash
    cd hypertone_app/mobile && npm install && npx cap add android && npx cap add ios && npx cap sync
    ```
- **Portable C++17 Real-Time DSP Core (`cpp_core/`):**
  - Zero-dependency header (`hypertone_dsp_core.hpp`) implementing exact $\Sigma^{-1}$ projection, Velvet Rhodes, Hollowbody/Tube Guitar, Upright Bass, and Prime-Tap Hall Reverb — drop-in ready for a future **JUCE AU / VST3 / AUv3** plugin!
  - Build & verify locally:
    ```bash
    g++ -O3 -std=c++17 hypertone_app/cpp_core/test_hypertone_cpp_core.cpp -o /tmp/test_hypertone_cpp && /tmp/test_hypertone_cpp
    ```

## Automated 4-OS Builds (GitHub Actions)

Trigger **Actions → `Build HYPERTONE (macOS, Windows, Android, iOS & C++ Core)` → Run workflow** to download ready-to-install artifacts:
- `HYPERTONE-macOS.zip` (`HYPERTONE.app`)
- `HYPERTONE-Windows` (`HYPERTONE.exe`)
- `HYPERTONE-Android-APK` (`app-debug.apk`)
- `HYPERTONE-iOS-XcodeProject` (unsigned Xcode workspace ready for direct iPhone install / TestFlight)
