@echo off
setlocal

set "TOOL_DIR=%~dp0"
set "VENV_DIR=%TOOL_DIR%\.venv"
set "VENV_PYTHON=%VENV_DIR%\Scripts\python.exe"
for %%I in ("%TOOL_DIR%..\..\.pycache") do set "PYTHONPYCACHEPREFIX=%%~fI"

if not defined CONVERTER_TOOL_SCRIPT (
    echo [ERROR] No converter tool script was specified.
    exit /b 1
)
if not exist "%CONVERTER_TOOL_SCRIPT%" (
    echo [ERROR] Converter tool script not found: %CONVERTER_TOOL_SCRIPT%
    exit /b 1
)
if not exist "%TOOL_DIR%requirements.txt" (
    echo [ERROR] Converter requirements file not found: %TOOL_DIR%requirements.txt
    exit /b 1
)

python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.10 or newer must be available as "python".
    exit /b 1
)

if not exist "%VENV_PYTHON%" (
    echo [INFO] Creating the converter's isolated Python environment.
    python -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Could not create the converter's virtual environment.
        exit /b 1
    )
)

"%VENV_PYTHON%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] The converter environment uses an unsupported Python version. Recreate it with Python 3.10 or newer.
    exit /b 1
)

"%VENV_PYTHON%" -c "import numpy, gguf" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing converter dependencies into its isolated environment.
    "%VENV_PYTHON%" -m pip install -r "%TOOL_DIR%requirements.txt"
    if errorlevel 1 (
        echo [ERROR] Could not install converter dependencies.
        exit /b 1
    )
)

"%VENV_PYTHON%" "%CONVERTER_TOOL_SCRIPT%" %*
exit /b %ERRORLEVEL%
