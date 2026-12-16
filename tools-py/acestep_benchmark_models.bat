@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..\.tools-py\acestep_benchmarks\acestep_benchmark_models.py") do set "CONVERTER_TOOL_SCRIPT=%%~fI"
call "%SCRIPT_DIR%acestep_models_converter\run_converter_tool.bat" %*
exit /b %ERRORLEVEL%
