@echo off
cd /d "%~dp0"
echo SECTION 2 - MOBILE SALES
echo.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run_mobile.py
) else (
    python run_mobile.py
)
echo.
pause
