@echo off
py -3.13 "%~dp0tools\annotate.py"
if errorlevel 1 pause
