@echo off
setlocal

REM Launch the FLIR Spinnaker SDK 4.4 installer from third_party\spinnaker-4.4
REM (see install_spinnaker_sdk.ps1).
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_spinnaker_sdk.ps1"
set "EXIT_CODE=%ERRORLEVEL%"

echo.
pause
endlocal & exit /b %EXIT_CODE%
