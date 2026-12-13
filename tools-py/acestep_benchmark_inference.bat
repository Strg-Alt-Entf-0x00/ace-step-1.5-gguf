@echo off
setlocal
for %%I in ("%~dp0..") do set "PROJECT_ROOT=%%~fI"
set "REFERENCE_ROOT=%PROJECT_ROOT%\.reference_codes\ACE-Step-1.5"
set "PYTHON=%REFERENCE_ROOT%\.venv\Scripts\python.exe"
for %%I in ("%PROJECT_ROOT%\.pycache") do set "PYTHONPYCACHEPREFIX=%%~fI"
if not exist "%PYTHON%" (
  echo [ERROR] Pinned reference environment is not prepared.
  echo Run tools-py\acestep_prepare_inference_benchmark.bat first.
  exit /b 1
)
set "ACE_STEP_PYTHON_ROOT=%REFERENCE_ROOT%"
"%PYTHON%" "%~dp0acestep_benchmarks\acestep_benchmark_inference.py" %*
exit /b %ERRORLEVEL%
