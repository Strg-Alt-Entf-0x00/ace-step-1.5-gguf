@echo off
setlocal
for %%I in ("%~dp0..") do set "PROJECT_ROOT=%%~fI"
set "REFERENCE_ROOT=%PROJECT_ROOT%\.reference_codes\ACE-Step-1.5"
set "REFERENCE_URL=https://github.com/ACE-Music/ACE-Step-1.5.git"
set "REFERENCE_REVISION=ca1e85fe9430179831e6bc6be790c332190a3866"

where git >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Git is required to prepare the pinned benchmark reference.
  exit /b 1
)

if not exist "%REFERENCE_ROOT%\.git\" (
  if exist "%REFERENCE_ROOT%" (
    echo [ERROR] The reference destination exists but is not a Git checkout.
    echo Preserve or relocate it manually before running this setup tool.
    exit /b 1
  )
  if not exist "%PROJECT_ROOT%\.reference_codes" mkdir "%PROJECT_ROOT%\.reference_codes"
  git clone --filter=blob:none --no-checkout --no-tags "%REFERENCE_URL%" "%REFERENCE_ROOT%"
  if errorlevel 1 exit /b 1
  git -C "%REFERENCE_ROOT%" fetch --depth 1 origin "%REFERENCE_REVISION%"
  if errorlevel 1 exit /b 1
  git -C "%REFERENCE_ROOT%" checkout --detach "%REFERENCE_REVISION%"
  if errorlevel 1 exit /b 1
)

for /f %%R in ('git -C "%REFERENCE_ROOT%" rev-parse HEAD 2^>nul') do set "ACTUAL_REVISION=%%R"
if not "%ACTUAL_REVISION%"=="%REFERENCE_REVISION%" (
  echo [ERROR] Existing reference checkout is not at the required pinned revision.
  echo Expected %REFERENCE_REVISION%, found %ACTUAL_REVISION%.
  echo No existing checkout or user files were changed.
  exit /b 1
)
if not exist "%REFERENCE_ROOT%\uv.lock" (
  echo [ERROR] The pinned reference checkout is missing uv.lock.
  exit /b 1
)

where uv >nul 2>nul
if errorlevel 1 (
  if not exist "%REFERENCE_ROOT%\install_uv.bat" (
    echo [ERROR] uv is unavailable and the reference uv installer is missing.
    exit /b 1
  )
  call "%REFERENCE_ROOT%\install_uv.bat" --silent
  if errorlevel 1 exit /b 1
  set "PATH=%USERPROFILE%\.local\bin;%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
)
where uv >nul 2>nul
if errorlevel 1 (
  echo [ERROR] uv installation completed but uv is still unavailable.
  exit /b 1
)

pushd "%REFERENCE_ROOT%"
uv sync --frozen --python 3.12
set "SYNC_EXIT=%ERRORLEVEL%"
popd
if not "%SYNC_EXIT%"=="0" exit /b %SYNC_EXIT%
if not exist "%REFERENCE_ROOT%\.venv\Scripts\python.exe" (
  echo [ERROR] uv sync completed without creating the expected Python environment.
  exit /b 1
)

echo Pinned ACE-Step Python benchmark environment is ready.
exit /b 0
