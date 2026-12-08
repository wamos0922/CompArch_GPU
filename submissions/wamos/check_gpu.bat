@echo off
REM Collects GPU / CUDA / compiler info into logs\00-env.txt so Claude can read it.
cd /d "%~dp0"
if not exist logs mkdir logs
set "LOG=logs\00-env.txt"
echo Checking your GPU and CUDA setup... please wait.
echo ==== date ==== > "%LOG%"
date /t >> "%LOG%"
time /t >> "%LOG%"
echo. >> "%LOG%"
echo ==== nvidia-smi ==== >> "%LOG%"
nvidia-smi >> "%LOG%" 2>&1
echo. >> "%LOG%"
echo ==== GPU details ==== >> "%LOG%"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version,clocks.max.sm,clocks.max.mem,power.limit --format=csv >> "%LOG%" 2>&1
echo. >> "%LOG%"
echo ==== nvcc --version ==== >> "%LOG%"
nvcc --version >> "%LOG%" 2>&1
echo. >> "%LOG%"
echo ==== where nvcc / cl / git ==== >> "%LOG%"
where nvcc >> "%LOG%" 2>&1
where cl >> "%LOG%" 2>&1
where git >> "%LOG%" 2>&1
echo. >> "%LOG%"
echo ==== CUDA toolkits installed ==== >> "%LOG%"
dir /b "%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA" >> "%LOG%" 2>&1
echo. >> "%LOG%"
echo ==== Visual Studio installs ==== >> "%LOG%"
"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -all -products * -format text -property displayName >> "%LOG%" 2>&1
"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -all -products * -property installationPath >> "%LOG%" 2>&1
echo. >> "%LOG%"
echo ==== Machine ==== >> "%LOG%"
powershell -NoProfile -Command "$c=Get-CimInstance Win32_ComputerSystem; $p=Get-CimInstance Win32_Processor; $o=Get-CimInstance Win32_OperatingSystem; 'Model: '+$c.Manufacturer+' '+$c.Model; 'CPU: '+$p.Name; 'RAM GB: '+[math]::Round($c.TotalPhysicalMemory/1GB,1); 'OS: '+$o.Caption+' '+$o.Version; 'Power plan: '+(powercfg /getactivescheme)" >> "%LOG%" 2>&1
powershell -NoProfile -Command "$b=Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue; if($b){'On AC power: '+($b.BatteryStatus -eq 2)}else{'No battery info'}" >> "%LOG%" 2>&1
echo.
echo Done. Results saved to submissions\wamos\%LOG%
echo Go back to Claude and say "checked".
pause
