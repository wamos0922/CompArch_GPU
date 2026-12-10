@echo off
REM Builds every submissions\<name>\main.cu and runs each 3 times on THIS GPU.
REM Saves everything to logs\compare-<time>.txt so the codes can be compared fairly.
setlocal enabledelayedexpansion
cd /d "%~dp0"
if not exist logs mkdir logs
if not exist cmp_bin mkdir cmp_bin
for /f %%t in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd-HHmmss"') do set "TS=%%t"
set "LOG=logs\compare-%TS%.txt"
set "RUNS=%~1"
if "%RUNS%"=="" set "RUNS=3"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "SUBS=%~dp0.."

where cl >nul 2>nul
if errorlevel 1 (
    if exist "!VSWHERE!" (
        for /f "usebackq delims=" %%i in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSPATH=%%i"
    )
    if defined VSPATH call "!VSPATH!\VC\Auxiliary\Build\vcvars64.bat" >nul
)

echo ==== %DATE% %TIME% ==== > "%LOG%"
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,power.draw,power.limit,clocks.sm,utilization.gpu --format=csv >> "%LOG%" 2>&1
echo Comparing all submissions on this GPU. This takes several minutes...

for /d %%S in ("%SUBS%\*") do (
    if exist "%%S\main.cu" if /i not "%%~nxS"=="_template" (
        echo Building %%~nxS ...
        echo ######## %%~nxS ######## >> "%LOG%"
        nvcc -O3 -arch=native -lineinfo -Xcompiler /wd4819 -I "%~dp0..\..\course" -o "cmp_bin\%%~nxS.exe" "%%S\main.cu" >> "%LOG%" 2>&1
        if errorlevel 1 (
            echo BUILD FAILED >> "%LOG%"
        ) else (
            for /L %%i in (1,1,%RUNS%) do (
                echo Running %%~nxS: run %%i of %RUNS%
                echo ===== %%~nxS run %%i ===== >> "%LOG%"
                "cmp_bin\%%~nxS.exe" >> "%LOG%" 2>&1
            )
        )
    )
)
echo.
echo Saved to submissions\wamos\%LOG%. Tell Claude "compared".
pause
