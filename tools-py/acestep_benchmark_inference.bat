@echo off
setlocal
set "REFERENCE_ROOT=%~dp0..\.reference_codes\ACE-Step-1.5"
set "PYTHON=%REFERENCE_ROOT%\.venv\Scripts\python.exe"
for %%I in ("%~dp0..\.pycache") do set "PYTHONPYCACHEPREFIX=%%~fI"
if not exist "%PYTHON%" (
  echo [ERROR] Official ACE-Step Python environment not found: %PYTHON%
  exit /b 1
)
set "ACE_STEP_PYTHON_ROOT=%REFERENCE_ROOT%"
"%PYTHON%" "%~dp0acestep_benchmarks\acestep_benchmark_inference.py" %*
exit /b %ERRORLEVEL%
