@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
set "CONVERTER_TOOL_SCRIPT=%SCRIPT_DIR%models_converter\benchmark_models.py"
call "%SCRIPT_DIR%models_converter\run_converter_tool.bat" %*
exit /b %ERRORLEVEL%
