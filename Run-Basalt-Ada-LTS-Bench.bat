@echo off
setlocal
title Basalt-Ada-LTS Offline Benchmark
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -File "%~dp0Basalt-Ada-LTS-offline-bench-v1.ps1" %*
set "RC=%errorlevel%"
echo.
if not defined BASALT_BENCH_NO_PAUSE pause
exit /b %RC%
