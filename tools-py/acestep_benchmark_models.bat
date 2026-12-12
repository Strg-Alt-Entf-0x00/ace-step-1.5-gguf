@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
set "CONVERTER_TOOL_SCRIPT=%SCRIPT_DIR%acestep_benchmarks\acestep_benchmark_models.py"
call "%SCRIPT_DIR%acestep_models_converter\run_converter_tool.bat" %*
exit /b %ERRORLEVEL%
