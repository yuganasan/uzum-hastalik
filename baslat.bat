@echo off
cd /d "%~dp0"
echo Hazirlaniyor, ilk acilis biraz surebilir...
python -m pip install -q -r requirements.txt
python gui.py
if errorlevel 1 pause
