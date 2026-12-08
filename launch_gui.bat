@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" /B ".venv\Scripts\pythonw.exe" "gui.py"
) else (
    start "" /B uv run --no-sync python "gui.py"
)
