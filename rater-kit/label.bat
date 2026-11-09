@echo off
rem Double-click to start labelling. Starts label.ps1 without changing any Windows setting.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0label.ps1" %*
pause
