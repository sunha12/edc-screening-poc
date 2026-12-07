@echo off
setlocal enabledelayedexpansion

rem ==================================================================
rem  EDC Screening PoC  -  stop demo servers
rem  Kills whatever is listening on 8000 / 4000 / 3000.
rem  Works even if you closed a server window by accident.
rem ==================================================================

echo.
echo   EDC Screening PoC  -  stop demo servers
echo   ----------------------------------------

for %%P in (8000 4000 3000) do (
  set "found="
  for /f "tokens=5" %%I in ('netstat -ano ^| findstr /r /c:"LISTENING" ^| findstr /c:":%%P "') do (
    if not "%%I"=="0" (
      set "found=1"
      echo   port %%P   pid %%I   killed
      taskkill /f /t /pid %%I >nul 2>&1
    )
  )
  if not defined found echo   port %%P   not running
)

echo   ----------------------------------------
echo   Done.
echo.
pause
