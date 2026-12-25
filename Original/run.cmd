@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
if /i "%~1"=="setup" goto setup
if /i "%~1"=="model" goto model
set "BUY_PORT=%~1"
if not defined BUY_PORT set "BUY_PORT=8501"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m streamlit run app.py --server.port "%BUY_PORT%"
) else (
    py -3 -m streamlit run app.py --server.port "%BUY_PORT%"
)
if errorlevel 1 (
    echo Run "run.cmd setup" once to install the project.
    pause
    exit /b 1
)
exit /b 0

:setup
if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv
    if errorlevel 1 exit /b 1
)
".venv\Scripts\python.exe" -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
call :model
exit /b %errorlevel%

:model
set "BUY_WEIGHT=resources\translation_model_big\model.safetensors"
set "BUY_HASH=9C4FB5FBA22FC64947213C1ADC0C9AC7F018CDA71A466EEA08231054EECF9851"
if exist "%BUY_WEIGHT%" (
    call :verify "%BUY_WEIGHT%"
    if not errorlevel 1 exit /b 0
)
echo Downloading the 478 MB offline Arabic translation model.
curl.exe -fL --retry 2 --connect-timeout 20 -o "%BUY_WEIGHT%.part" "https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-ar/resolve/ae9f1b2fd512000ca9440eb3b8ec9aa9acb298ac/model.safetensors"
if errorlevel 1 exit /b 1
call :verify "%BUY_WEIGHT%.part"
if errorlevel 1 (
    echo The downloaded model failed verification. Run "run.cmd model" to retry.
    exit /b 1
)
move /Y "%BUY_WEIGHT%.part" "%BUY_WEIGHT%" >nul
exit /b %errorlevel%

:verify
powershell.exe -NoLogo -NoProfile -Command "if ((Get-FileHash -LiteralPath '%~1' -Algorithm SHA256 -ErrorAction Stop).Hash -ne $env:BUY_HASH) { exit 1 }"
exit /b %errorlevel%
