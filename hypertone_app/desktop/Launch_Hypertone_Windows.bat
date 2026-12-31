@echo off
cd /d "%~dp0..\.."
echo === Starting HYPERTONE STUDIO DESKTOP (Windows) ===
if not exist ".venv\Scripts\python.exe" (
  echo First run: creating local .venv and installing core audio dependencies...
  py -m venv .venv || python -m venv .venv
  .venv\Scripts\python.exe -m pip install --upgrade pip
  .venv\Scripts\python.exe -m pip install numpy scipy soundfile
  .venv\Scripts\python.exe -m pip install pywebview sounddevice mido python-rtmidi
)
.venv\Scripts\python.exe hypertone_app\desktop\hypertone_desktop.py
pause
