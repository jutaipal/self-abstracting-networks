@echo off
REM Double-click on Windows 10/11 (auto-detects NVIDIA CUDA GPU!) to launch METAPAINTER STUDIO MK.IV
setlocal enabledelayedexpansion
cd /d "%~dp0\..\.."

echo === METAPAINTER STUDIO MK.IV (Windows Desktop + iPhone/Android Wi-Fi Pairing) ===

REM Prefer Windows Python Launcher (`py -3`) over Microsoft Store stub `python`
set "PY_CMD="
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 --version >nul 2>nul && set "PY_CMD=py -3"
)
if "%PY_CMD%"=="" (
    where python >nul 2>nul && set "PY_CMD=python"
)
if "%PY_CMD%"=="" (
    echo ERROR: Python 3.10+ not found. Install from https://www.python.org/downloads/ (check "Add Python to PATH").
    pause
    exit /b 1
)

set VENV_DIR=.venv-metapainter
if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo [1/2] Creating isolated Python virtual environment in %VENV_DIR%...
    %PY_CMD% -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment.
        pause
        exit /b 1
    )
    call "%VENV_DIR%\Scripts\activate.bat"
    python -m pip install --upgrade pip

    where nvidia-smi >nul 2>nul
    if %errorlevel%==0 (
        echo [2/2] NVIDIA GPU detected! Installing PyTorch CUDA 12.4 + Diffusers + native desktop window...
        python -m pip install "torch>=2.2" --index-url https://download.pytorch.org/whl/cu124
    ) else (
        echo [2/2] No NVIDIA GPU detected; installing PyTorch CPU + Diffusers + native desktop window...
        python -m pip install "torch>=2.2"
    )
    python -m pip install "diffusers>=0.28" "transformers>=4.40" "accelerate>=0.30" "pillow>=10.0" "numpy>=1.26" "scipy>=1.11"
    python -m pip install "pywebview>=5.0" || echo Note: pywebview optional -- will open cleanly in Edge/Chrome.
) else (
    call "%VENV_DIR%\Scripts\activate.bat"
)

set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1

echo Launching METAPAINTER STUDIO MK.IV (first launch downloads SD-Turbo weights once)...
python visionary_creativity\metapainter_desktop.py --lan --port 8769
pause
