@echo off
setlocal

set SCRIPT_DIR=%~dp0
set PS_SCRIPT=%SCRIPT_DIR%scripts\deploy_all.ps1

if not exist "%PS_SCRIPT%" (
  echo deploy script not found: %PS_SCRIPT%
  exit /b 1
)

set START_API=
set INSTALL_OCR=
set INSTALL_EDGE=
set SKIP_LINT=
set SKIP_TESTS=

for %%A in (%*) do (
  if /I "%%~A"=="--start-api" set START_API=-StartApi
  if /I "%%~A"=="--install-ocr" set INSTALL_OCR=-InstallOcr
  if /I "%%~A"=="--install-edge" set INSTALL_EDGE=-InstallEdge
  if /I "%%~A"=="--skip-lint" set SKIP_LINT=-SkipLint
  if /I "%%~A"=="--skip-tests" set SKIP_TESTS=-SkipTests
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%PS_SCRIPT%" %START_API% %INSTALL_OCR% %INSTALL_EDGE% %SKIP_LINT% %SKIP_TESTS%
exit /b %ERRORLEVEL%
