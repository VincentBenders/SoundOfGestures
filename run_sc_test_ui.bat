@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe soundcontroller_test_ui.py
) else (
    python soundcontroller_test_ui.py
)
pause
