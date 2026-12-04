@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe soundscape_controller_02.py
) else (
    python soundscape_controller_02.py
)
pause
