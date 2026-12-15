@echo off
setlocal
"%~dp0runtime\python.exe" -X utf8 -B "%~dp0run.py" codex login
if errorlevel 1 pause
