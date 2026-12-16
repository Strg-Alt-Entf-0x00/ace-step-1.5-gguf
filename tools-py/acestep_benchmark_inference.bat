@echo off
setlocal
for %%I in ("%~dp0..") do set "PROJECT_ROOT=%%~fI"
set "REFERENCE_ROOT=%PROJECT_ROOT%\.reference_codes\ACE-Step-1.5"
set "PYTHON=%REFERENCE_ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo [ERROR] Pinned reference environment is not prepared.
  echo Run tools-py\acestep_prepare_inference_benchmark.bat first.
  exit /b 1
)
set "ACE_STEP_PYTHON_ROOT=%REFERENCE_ROOT%"
"%PYTHON%" "%PROJECT_ROOT%\.tools-py\acestep_benchmarks\acestep_benchmark_inference.py" %*
exit /b %ERRORLEVEL%
