@echo off
setlocal
title Basalt-Ada-LTS Uninstall
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0uninstall.ps1" %*
set "RC=%errorlevel%"
echo.
if not defined BASALT_UNINSTALL_NO_PAUSE if not defined BASALT_INSTALL_NO_PAUSE pause
exit /b %RC%
