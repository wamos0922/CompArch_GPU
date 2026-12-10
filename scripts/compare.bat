@echo off
REM Times src\main.cu and every versions\*.cu on this GPU (3 runs each).
REM Usage: scripts\compare.bat [runs]
setlocal
cd /d "%~dp0\.."
set "RUNS=%~1"
if "%RUNS%"=="" set "RUNS=3"
call scripts\run.bat src\main.cu %RUNS%
for %%F in (versions\*.cu) do call scripts\run.bat "%%F" %RUNS%
echo.
echo All logs are in results\logs\
