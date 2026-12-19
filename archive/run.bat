@echo off
cd /d "%~dp0.."
if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe archive\soundscape_controller.py
) else (
    python archive\soundscape_controller.py
)
pause
