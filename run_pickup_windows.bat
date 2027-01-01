@echo off
rem Project 2: the Boulder Pickup window (weigh, then lift, with operator override). Double-click it.
rem It needs only the packages (uv sync, run here on first use), not the data/ folder of Project 1.
rem Extra arguments are passed on, e.g.  run_pickup_windows.bat --belief scan --scan 21 --true 19
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
where uv >nul 2>nul
if errorlevel 1 (
  echo uv is not installed. Install it with this command in PowerShell:
  echo     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  echo then open a NEW terminal and run this file again.
  pause
  exit /b 1
)
uv run python -m app.pickup %*
if errorlevel 1 pause
