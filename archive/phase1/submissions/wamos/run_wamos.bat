@echo off
REM Builds submissions\wamos\main.cu, runs it 5 times, saves everything to logs\run-<time>.txt
REM Works from a normal double-click: it loads the Visual Studio compiler by itself.
setlocal enabledelayedexpansion
cd /d "%~dp0"
if not exist logs mkdir logs
for /f %%t in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd-HHmmss"') do set "TS=%%t"
set "LOG=logs\run-%TS%.txt"
set "RUNS=%~1"
if "%RUNS%"=="" set "RUNS=5"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"

echo Building and running... the window shows the results when done.
echo ==== %DATE% %TIME% ==== > "%LOG%"
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,power.draw,clocks.sm,utilization.gpu --format=csv >> "%LOG%" 2>&1
powershell -NoProfile -Command "$b=Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue; if($b){'On AC power: '+($b.BatteryStatus -eq 2)}" >> "%LOG%" 2>&1

where cl >nul 2>nul
if errorlevel 1 (
    if exist "!VSWHERE!" (
        for /f "usebackq delims=" %%i in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSPATH=%%i"
    )
    if defined VSPATH (
        call "!VSPATH!\VC\Auxiliary\Build\vcvars64.bat" >nul
    ) else (
        echo ERROR: Visual Studio C++ compiler not found. Install "Build Tools for Visual Studio" with "Desktop development with C++". >> "%LOG%"
    )
)

echo ==== build ==== >> "%LOG%"
nvcc --version >> "%LOG%" 2>&1
nvcc -O3 -arch=native -lineinfo -Xptxas -v -Xcompiler /wd4819 -I "%~dp0..\..\course" -o main.exe main.cu >> "%LOG%" 2>&1
if errorlevel 1 (
    echo BUILD FAILED >> "%LOG%"
    type "%LOG%"
    echo.
    echo BUILD FAILED. Saved to submissions\wamos\%LOG%. Tell Claude "ran".
    pause
    exit /b 1
)

for /L %%i in (1,1,%RUNS%) do (
    echo ===== run %%i of %RUNS% ===== >> "%LOG%"
    main.exe >> "%LOG%" 2>&1
)
type "%LOG%"
echo.
echo Saved to submissions\wamos\%LOG%. Tell Claude "ran".
pause
