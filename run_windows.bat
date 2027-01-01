@echo off
rem Bennu Defense: start the simulator on Windows (run setup_windows.bat once first).
rem Extra arguments are passed on, e.g.  run_windows.bat --cores 6
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
uv run python -m app.main %*
if errorlevel 1 pause
