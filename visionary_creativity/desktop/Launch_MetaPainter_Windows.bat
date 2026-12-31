@echo off
REM Double-click on Windows 10/11 (auto-detects NVIDIA CUDA GPU!) to launch METAPAINTER STUDIO MK.III
setlocal enabledelayedexpansion
cd /d "%~dp0\..\.."

echo === METAPAINTER STUDIO MK.III (Windows Desktop + iPhone/Android Wi-Fi Pairing) ===

set VENV_DIR=.venv-metapainter
if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo [1/2] Creating isolated Python virtual environment in %VENV_DIR%...
    python -m venv "%VENV_DIR%"
    call "%VENV_DIR%\Scripts\activate.bat"
    python -m pip install --upgrade pip

    where nvidia-smi >nul 2>nul
    if %errorlevel%==0 (
        echo [2/2] NVIDIA GPU detected! Installing PyTorch CUDA 12.4 + Diffusers + native desktop window...
        python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
    ) else (
        echo [2/2] No NVIDIA GPU detected; installing PyTorch CPU + Diffusers + native desktop window...
        python -m pip install torch
    )
    python -m pip install diffusers transformers accelerate pillow numpy scipy pywebview
) else (
    call "%VENV_DIR%\Scripts\activate.bat"
)

set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1

echo Launching METAPAINTER STUDIO MK.III (first launch downloads SD-Turbo weights once)...
python visionary_creativity\metapainter_desktop.py --lan --port 8769
pause
