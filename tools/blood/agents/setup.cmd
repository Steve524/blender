@echo off
for /d %%v in ("%~dp0blender\*") do if exist "%%v\python\bin\python.exe" "%%v\python\bin\python.exe" "%~dp0setup.py"
pause
