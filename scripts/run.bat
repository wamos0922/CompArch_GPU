@echo off
REM Build and time ANY version on this GPU (Windows). Saves the full output to results\logs\.
REM Works from any terminal or a double-click: loads the Visual Studio compiler by itself.
REM Usage: scripts\run.bat <file.cu> [runs]
REM   scripts\run.bat src\main.cu
REM   scripts\run.bat versions\v3_warptile.cu 5
setlocal enabledelayedexpansion
cd /d "%~dp0\.."
set "SRC=%~1"
set "RUNS=%~2"
if "%RUNS%"=="" set "RUNS=5"
if "%SRC%"=="" set "SRC=src\main.cu"
if not exist "%SRC%" (
    echo Not found: %SRC%
    echo Usage: scripts\run.bat ^<file.cu^> [runs]
    exit /b 1
)
set "NAME=%~n1"
if "%NAME%"=="" set "NAME=main"
if /i "%SRC%"=="src\main.cu" set "NAME=main"
if not exist build mkdir build
if not exist results\logs mkdir results\logs
for /f %%t in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd-HHmmss"') do set "TS=%%t"
set "LOG=results\logs\%NAME%-%COMPUTERNAME%-%TS%.txt"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"

where cl >nul 2>nul
if errorlevel 1 (
    if exist "!VSWHERE!" (
        for /f "usebackq delims=" %%i in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSPATH=%%i"
    )
    if defined VSPATH call "!VSPATH!\VC\Auxiliary\Build\vcvars64.bat" >nul
)

echo ==== %SRC%  %DATE% %TIME% ==== > "%LOG%"
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,power.draw,clocks.sm --format=csv >> "%LOG%" 2>&1
echo Building %SRC% ...
nvcc -O3 -arch=native -lineinfo -Xptxas -v -Xcompiler /wd4819 -I course -o "build\%NAME%.exe" "%SRC%" >> "%LOG%" 2>&1
if errorlevel 1 (
    type "%LOG%"
    echo BUILD FAILED. Log: %LOG%
    exit /b 1
)
for /L %%i in (1,1,%RUNS%) do (
    echo ===== run %%i of %RUNS% ===== >> "%LOG%"
    "build\%NAME%.exe" >> "%LOG%" 2>&1
)
type "%LOG%"
echo.
echo Log saved: %LOG%  -^> add a row to results\RESULTS.md
