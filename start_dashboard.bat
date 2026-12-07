@echo off
cd /d "%~dp0"
echo Starting MyEdgeCraft AI Web Dashboard at http://127.0.0.1:8765 ...
".venv\Scripts\python.exe" run_dashboard.py
pause
