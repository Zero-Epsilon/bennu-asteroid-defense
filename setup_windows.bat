@echo off
rem Bennu Defense: one-time setup on Windows. Double-click it, or run it from a terminal in this folder.
rem It installs Python 3.12 and the packages (uv), builds data/ from JPL data (internet, about 10 minutes),
rem then checks the set-up. Steps whose files already exist are skipped, so it is safe to run again.
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1

where uv >nul 2>nul
if errorlevel 1 (
  echo uv is not installed. Install it with this command in PowerShell:
  echo     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  echo then open a NEW terminal and run setup_windows.bat again.
  goto :fail
)

echo.
echo [1/6] Python 3.12 and the packages (uv sync)
uv sync || goto :fail

echo.
echo [2/6] JPL ephemerides and Bennu's SBDB record (JPL Horizons, a few minutes)
if exist "data\ephemeris.npz" if exist "data\sbdb_bennu.json" (
  echo     already there
  goto :fit
)
uv run python -m scripts.fetch_data --only ephem || goto :fail

:fit
echo.
echo [3/6] Bennu's Yarkovsky / solar-pressure fit (about 1 minute)
if exist "data\bennu_nongrav_fit.json" (
  echo     already there
  goto :nominal
)
uv run python -m scripts.fit_bennu || goto :fail

:nominal
echo.
echo [4/6] Bennu's nominal orbit and state-transition matrix (about 2 minutes)
if exist "data\bennu_nominal.npz" (
  echo     already there
  goto :scenario
)
uv run python -m scripts.precompute || goto :fail

:scenario
echo.
echo [5/6] The keyhole scenario (about 2 minutes)
if exist "data\scenario_keyhole.json" if exist "data\bennu_vi.npz" (
  echo     already there
  goto :check
)
uv run python -m scripts.make_scenario || goto :fail

:check
echo.
echo [6/6] Checking the set-up
uv run python -m scripts.check_setup || goto :fail

echo.
echo Setup complete. Start the simulator with run_windows.bat
pause
exit /b 0

:fail
echo.
echo Setup stopped at the step above. Copy everything in this window and send it.
pause
exit /b 1
