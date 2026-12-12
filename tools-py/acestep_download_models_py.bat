@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
set "TOOL_DIR=%SCRIPT_DIR%acestep_models_downloader"
set "VENV_DIR=%TOOL_DIR%\.venv"
set "VENV_PYTHON=%VENV_DIR%\Scripts\python.exe"
set "DOWNLOADER_SCRIPT=%TOOL_DIR%\acestep_download_models_py.py"
for %%I in ("%SCRIPT_DIR%..\.pycache") do set "PYTHONPYCACHEPREFIX=%%~fI"

if not exist "%DOWNLOADER_SCRIPT%" (
    echo [ERROR] Downloader script not found: %DOWNLOADER_SCRIPT%
    exit /b 1
)
if not exist "%TOOL_DIR%\requirements.txt" (
    echo [ERROR] Downloader requirements file not found: %TOOL_DIR%\requirements.txt
    exit /b 1
)

python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.10 or newer must be available as "python".
    exit /b 1
)

if not exist "%VENV_PYTHON%" (
    echo [INFO] Creating the downloader's isolated Python environment.
    python -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Could not create the downloader's virtual environment.
        exit /b 1
    )
)

"%VENV_PYTHON%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] The downloader environment uses an unsupported Python version. Recreate it with Python 3.10 or newer.
    exit /b 1
)

"%VENV_PYTHON%" -c "import huggingface_hub" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing downloader dependencies into its isolated environment.
    "%VENV_PYTHON%" -m pip install -r "%TOOL_DIR%\requirements.txt"
    if errorlevel 1 (
        echo [ERROR] Could not install downloader dependencies.
        exit /b 1
    )
)

"%VENV_PYTHON%" "%DOWNLOADER_SCRIPT%" %*
exit /b %ERRORLEVEL%
