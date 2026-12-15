@echo off
setlocal

set "PROJECT_ROOT=%~dp0.."
set "CONVERTER="
for %%B in (Release-check cuda-Release Debug e2e) do (
    if not defined CONVERTER if exist "%PROJECT_ROOT%\.builds\%%B\bin\Release\acestep-gguf-convert.exe" (
        set "CONVERTER=%PROJECT_ROOT%\.builds\%%B\bin\Release\acestep-gguf-convert.exe"
    )
    if not defined CONVERTER if exist "%PROJECT_ROOT%\.builds\%%B\bin\Debug\acestep-gguf-convert.exe" (
        set "CONVERTER=%PROJECT_ROOT%\.builds\%%B\bin\Debug\acestep-gguf-convert.exe"
    )
)

if not defined CONVERTER (
    echo [ERROR] Native converter not found. Build it with:
    echo         cmake --build .builds\Release-check --config Release --target acestep-gguf-convert
    exit /b 1
)

"%CONVERTER%" %*
exit /b %ERRORLEVEL%
