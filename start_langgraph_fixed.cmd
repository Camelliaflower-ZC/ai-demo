@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist "%LOCALAPPDATA%\Temp" mkdir "%LOCALAPPDATA%\Temp"
set "TEMP=%LOCALAPPDATA%\Temp"
set "TMP=%TEMP%"

if not exist ".venv-studio\Scripts\python.exe" (
    echo LangGraph Python environment was not found: .venv-studio
    echo Create the environment and install requirements-studio.txt first.
    pause
    exit /b 1
)

powershell.exe -NoProfile -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:2024/ok' -TimeoutSec 3 -UseBasicParsing; if ($r.StatusCode -eq 200) { exit 0 }; exit 1 } catch { exit 1 }" >nul 2>&1
if not errorlevel 1 (
    echo LangGraph is already running. Opening Studio...
    start "" "https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024"
    exit /b 0
)

echo Starting LangGraph. Keep this window open while using the app.
echo The service will stop when this window is closed.
".venv-studio\Scripts\python.exe" -m langgraph_cli dev --no-reload
if errorlevel 1 (
    echo LangGraph failed to start. Please check the message above.
    pause
    exit /b 1
)
pause
