@echo off
setlocal
title Basalt-Ada-LTS Setup
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set "RC=%errorlevel%"
echo.
if not defined BASALT_INSTALL_NO_PAUSE pause
exit /b %RC%
