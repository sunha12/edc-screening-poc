@echo off
setlocal

rem ==================================================================
rem  EDC Screening PoC  -  rebuild api and web
rem  Run this after changing any code. The demo serves production
rem  builds, which do not pick up source changes on their own.
rem  Takes about 3 minutes.
rem ==================================================================

set "ROOT=%~dp0"
set "ROOT=%ROOT:~0,-1%"

echo.
echo   Rebuilding  (about 3 minutes)
echo   ----------------------------------------
echo.

echo   [1/2] api
call npm run build --prefix "%ROOT%pi"
if errorlevel 1 goto failed

echo   [2/2] web
call npm run build --prefix "%ROOT%\web"
if errorlevel 1 goto failed

echo.
echo   ----------------------------------------
echo   Build done. Run stop-demo.bat, then
echo   start-demo.bat again.
echo.
pause
exit /b 0

:failed
echo.
echo   [!] Build failed - see the errors above.
echo.
pause
exit /b 1
