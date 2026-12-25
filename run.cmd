@echo off
setlocal
set "ROOT=%~dp0"
set "VERSION=Updated"
if /i "%~1"=="Original" set "VERSION=Original"
if /i "%~1"=="Updated" set "VERSION=Updated"
if /i "%~1"=="setup" goto setup
if /i "%~2"=="setup" goto setup
if /i "%~1"=="model" goto model
if /i "%~2"=="model" goto model
set "PORT=8504"
if /i "%VERSION%"=="Original" set "PORT=8501"
if not "%~2"=="" set "PORT=%~2"
if not defined OPENBLAS_NUM_THREADS set "OPENBLAS_NUM_THREADS=1"
if not defined OMP_NUM_THREADS set "OMP_NUM_THREADS=1"
if not defined MKL_NUM_THREADS set "MKL_NUM_THREADS=1"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
pushd "%ROOT%%VERSION%"
if exist "%ROOT%.venv\Scripts\python.exe" goto venv
if exist "%ROOT%.runtime" goto localruntime
py -3 -m streamlit run app.py --server.port "%PORT%"
goto finish
:venv
"%ROOT%.venv\Scripts\python.exe" -m streamlit run app.py --server.port "%PORT%"
goto finish
:localruntime
set "PYTHONPATH=%ROOT%.runtime"
py -3.14 -m streamlit run app.py --server.port "%PORT%"
:finish
set "RESULT=%ERRORLEVEL%"
popd
if not "%RESULT%"=="0" echo Run run.cmd setup to install the project dependencies.
exit /b %RESULT%
:setup
if exist "%ROOT%.venv\Scripts\python.exe" goto install
if not exist "%ROOT%.runtime" goto create
set "PYTHONPATH=%ROOT%.runtime"
py -3.14 -c "import streamlit, pandas, sklearn, numpy, nltk, torch, transformers, sentencepiece, sacrebleu, ipykernel, sacremoses" >nul 2>&1
if not errorlevel 1 goto model
set "PYTHONPATH="
:create
py -3 -m venv "%ROOT%.venv"
if errorlevel 1 exit /b 1
:install
"%ROOT%.venv\Scripts\python.exe" -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 exit /b 1
"%ROOT%.venv\Scripts\python.exe" -m pip install -r "%ROOT%requirements.txt"
if errorlevel 1 exit /b 1
goto model
:model
set "WEIGHT=%ROOT%models\translation_model_big\model.safetensors"
set "EXPECTED=9C4FB5FBA22FC64947213C1ADC0C9AC7F018CDA71A466EEA08231054EECF9851"
if exist "%WEIGHT%" (
    call :verify "%WEIGHT%"
    if not errorlevel 1 exit /b 0
)
echo Downloading the Arabic translation checkpoint.
curl.exe -fL --retry 2 --connect-timeout 20 -o "%WEIGHT%.part" "https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-ar/resolve/ae9f1b2fd512000ca9440eb3b8ec9aa9acb298ac/model.safetensors"
if errorlevel 1 exit /b 1
call :verify "%WEIGHT%.part"
if errorlevel 1 (
    echo Checkpoint verification failed.
    exit /b 1
)
move /Y "%WEIGHT%.part" "%WEIGHT%" >nul
exit /b %ERRORLEVEL%
:verify
py -3 -c "import hashlib,sys; sys.exit(0 if hashlib.file_digest(open(sys.argv[1], 'rb'), 'sha256').hexdigest().upper() == sys.argv[2].upper() else 1)" "%~1" "%EXPECTED%"
exit /b %ERRORLEVEL%
