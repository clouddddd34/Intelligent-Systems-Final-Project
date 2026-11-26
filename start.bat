@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 goto failure
)
if not exist ".venv\Scripts\streamlit.exe" (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto failure
)
".venv\Scripts\python.exe" -m streamlit run app.py
exit /b %errorlevel%
:failure
echo Setup failed. Check that Python 3.11 or newer is installed and the internet connection works.
pause
exit /b 1
