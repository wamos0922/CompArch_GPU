@echo off
REM Build and run one submission on your own GPU (Windows).
REM Run inside "x64 Native Tools Command Prompt for VS".
REM Usage: scripts\run.bat ^<your-folder-name^> [runs]
REM   scripts\run.bat haikal        builds submissions\haikal\main.cu, runs it 3 times
REM   scripts\run.bat _template     the unchanged naive code (to measure the baseline)
setlocal
cd /d "%~dp0\.."
if "%~1"=="" (
    echo Usage: scripts\run.bat ^<your-folder-name^> [runs]
    exit /b 1
)
set "NAME=%~1"
set "RUNS=%~2"
if "%RUNS%"=="" set "RUNS=3"
set "DIR=submissions\%NAME%"
if not exist "%DIR%\main.cu" (
    echo Not found: %DIR%\main.cu  - did you copy submissions\_template to submissions\%NAME%?
    exit /b 1
)
echo Building %DIR%\main.cu ...
nvcc -O3 -arch=native -lineinfo -Xcompiler /wd4819 -I course -o "%DIR%\main.exe" "%DIR%\main.cu"
if errorlevel 1 (
    echo BUILD FAILED. Are you in the "x64 Native Tools Command Prompt for VS"?
    exit /b 1
)
for /L %%i in (1,1,%RUNS%) do (
    echo ===== run %%i of %RUNS% =====
    "%DIR%\main.exe"
)
echo ==========================================
echo Take the median of the "yours" times above and add it to %DIR%\NOTES.md
