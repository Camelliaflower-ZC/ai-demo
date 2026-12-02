@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Project Python environment was not found.
    echo Create it with: uv venv --python 3.12 .venv
    echo Then install dependencies with: uv pip install --python .venv\Scripts\python.exe -r requirements.txt
    pause
    exit /b 1
)

if not exist "app.py" (
    echo app.py was not found in this folder.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m streamlit run ".\app.py"
if errorlevel 1 pause
