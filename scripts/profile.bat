@echo off
REM Time per kernel with Nsight Systems (nsys). Saves results to results\profiles\.
REM Usage: scripts\profile.bat [file.cu]      (default: src\main.cu)
REM   scripts\profile.bat versions\v3_warptile.cu
setlocal enabledelayedexpansion
cd /d "%~dp0\.."
set "SRC=%~1"
if "%SRC%"=="" set "SRC=src\main.cu"
if not exist "%SRC%" (
    echo Not found: %SRC%
    exit /b 1
)
set "NAME=%~n1"
if "%NAME%"=="" set "NAME=main"
if /i "%SRC%"=="src\main.cu" set "NAME=main"
if not exist build mkdir build
if not exist results\profiles mkdir results\profiles
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"

REM --- find nsys ---
set "NSYS="
for /f "delims=" %%P in ('where nsys 2^>nul') do if not defined NSYS set "NSYS=%%P"
if not defined NSYS (
    for /d %%D in ("%ProgramFiles%\NVIDIA Corporation\Nsight Systems *") do (
        if exist "%%D\target-windows-x64\nsys.exe" set "NSYS=%%D\target-windows-x64\nsys.exe"
    )
)
if not defined NSYS (
    echo nsys was not found.
    echo Install "Nsight Systems" from https://developer.nvidia.com/nsight-systems
    echo ^(or re-run the CUDA Toolkit installer, Custom, and tick Nsight Systems^), then try again.
    exit /b 1
)
echo Using nsys: !NSYS!

REM --- compiler ---
where cl >nul 2>nul
if errorlevel 1 (
    if exist "!VSWHERE!" (
        for /f "usebackq delims=" %%i in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSPATH=%%i"
    )
    if defined VSPATH call "!VSPATH!\VC\Auxiliary\Build\vcvars64.bat" >nul
)

for /f %%t in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd-HHmmss"') do set "TS=%%t"
set "OUT=results\profiles\%NAME%-%COMPUTERNAME%-%TS%"

echo Building %SRC% ...
nvcc -O3 -arch=native -lineinfo -Xcompiler /wd4819 -I course -o "build\%NAME%_prof.exe" "%SRC%"
if errorlevel 1 (
    echo BUILD FAILED
    exit /b 1
)

echo Profiling (this runs the whole program once, about 1-2 minutes) ...
"!NSYS!" profile --trace=cuda --force-overwrite=true -o "%OUT%" "build\%NAME%_prof.exe" > "%OUT%_program.txt" 2>&1
if not exist "%OUT%.nsys-rep" (
    type "%OUT%_program.txt"
    echo nsys profile FAILED, see above.
    exit /b 1
)

"!NSYS!" stats --report cuda_gpu_kern_sum --format table "%OUT%.nsys-rep" > "%OUT%_kernels.txt" 2>&1
"!NSYS!" stats --report cuda_gpu_kern_sum --format csv --output "%OUT%" "%OUT%.nsys-rep" >nul 2>&1

echo.
echo ================= Time per kernel =================
type "%OUT%_kernels.txt"
echo.
echo Kernels named naive_* are the course baseline; the others are ours.
echo Each of our kernels runs 13 times (2 warm-ups + 10 timed + 1 check): use the Avg column.
echo Saved: %OUT%_kernels.txt  (and .csv). The big .nsys-rep file is not committed; open it in Nsight Systems for screenshots.
