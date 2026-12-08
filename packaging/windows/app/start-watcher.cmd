@echo off
echo Keep this window open for automatic dispatch. Press Ctrl+C to stop the watcher.
call "%~dp0scheduleurm.cmd" watch --interval 60 --resource-log-interval 300 --heartbeat 3600
if errorlevel 1 pause
