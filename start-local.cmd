@echo off
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -m jupyterlab "Code/Symbolic Rgegression.ipynb"
if errorlevel 1 pause
