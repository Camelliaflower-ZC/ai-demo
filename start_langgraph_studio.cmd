@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist "%LOCALAPPDATA%\Temp" mkdir "%LOCALAPPDATA%\Temp"
if not exist "%LOCALAPPDATA%\Temp" goto :temp_failed
set "TEMP=%LOCALAPPDATA%\Temp"
set "TMP=%TEMP%"

if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo Created .env from .env.example.
    echo Fill in MODEL_PROVIDER, MODEL_NAME, MODEL_API_KEY and JOB_SEARCH_API_KEY.
    start "" notepad.exe ".env"
    echo Save the file, close Notepad, then press any key to continue.
    pause >nul
)

where uv >nul 2>nul
if errorlevel 1 (
    echo uv was not found. Install uv, then run this file again.
    pause
    exit /b 1
)

if not exist ".venv-studio\Scripts\python.exe" (
    uv venv --python 3.12 .venv-studio
    if errorlevel 1 goto :failed
)

if not exist ".venv-studio\Scripts\langgraph.exe" (
    echo Installing LangGraph Studio dependencies in .venv-studio...
    uv pip install --python .\.venv-studio\Scripts\python.exe "langgraph>=0.2,<2.0" "langchain>=0.3,<2.0" "langchain-community>=0.3,<2.0" "langchain-openai>=0.2,<2.0" "pydantic>=2.7,<3.0" "pypdf>=5.0" "docx2txt>=0.8" "requests>=2.32" "langgraph-cli[inmem]>=0.2,<1.0"
    if errorlevel 1 goto :failed
)

".venv-studio\Scripts\langgraph.exe" dev
pause
exit /b 0

:failed
echo Studio setup failed. Review the error above and try again.
pause
exit /b 1

:temp_failed
echo Could not create the local Windows temp folder: %LOCALAPPDATA%\Temp
pause
exit /b 1
