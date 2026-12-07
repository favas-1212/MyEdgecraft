@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" run_scanner.py --watch 60
pause
