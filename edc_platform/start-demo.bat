@echo off
setlocal

rem ==================================================================
rem  EDC Screening PoC  -  start demo servers
rem    model 8000  ->  api 4000  ->  web 3000
rem  Three console windows open and stay up until you close them
rem  or shut the machine down.
rem
rem  The web server runs the production build. If you changed any
rem  code under web/ or api/, run rebuild.bat first.
rem
rem  ASCII only on purpose. Korean text in a .bat breaks the cmd
rem  parser whenever the console codepage differs from the file
rem  encoding. Korean notes live in demo-servers-README.md.
rem ==================================================================

set "ROOT=%~dp0"
set "ROOT=%ROOT:~0,-1%"

echo.
echo   EDC Screening PoC  -  demo servers
echo   ----------------------------------------
echo.

rem --- 1. model -----------------------------------------------------
set "BUSY="
netstat -ano | findstr /r /c:"LISTENING" | findstr /c:":8000 " >nul
if not errorlevel 1 set "BUSY=1"
if "%BUSY%"=="1" echo   [=] 8000  model  already running
if "%BUSY%"=="1" goto api
echo   [+] 8000  model  starting
start "EDC model :8000" cmd /k python -m uvicorn app:app --port 8000 --app-dir "%ROOT%\model"
echo       waiting - it reads the reference table, about 10s
set /a tries=0

:waitmodel
timeout /t 2 /nobreak >nul
curl -s -o nul http://127.0.0.1:8000/health
if not errorlevel 1 goto api
set /a tries+=1
if %tries% lss 20 goto waitmodel
echo   [!] model did not come up - check its window

rem --- 2. api -------------------------------------------------------
:api
set "BUSY="
netstat -ano | findstr /r /c:"LISTENING" | findstr /c:":4000 " >nul
if not errorlevel 1 set "BUSY=1"
if "%BUSY%"=="1" echo   [=] 4000  api    already running
if "%BUSY%"=="1" goto web
echo   [+] 4000  api    starting
rem  /D sets the working directory - the api resolves data\app.db from it
start "EDC api :4000" /D "%ROOT%\api" cmd /k node dist\server.js
timeout /t 6 /nobreak >nul

rem --- 3. web -------------------------------------------------------
:web
set "BUSY="
netstat -ano | findstr /r /c:"LISTENING" | findstr /c:":3000 " >nul
if not errorlevel 1 set "BUSY=1"
if "%BUSY%"=="1" echo   [=] 3000  web    already running
if "%BUSY%"=="1" goto done
echo   [+] 3000  web    starting
start "EDC web :3000" cmd /k npm run start --prefix "%ROOT%\web"
timeout /t 7 /nobreak >nul

:done
echo.
echo   ----------------------------------------
echo   Ready.    http://localhost:3000
echo.
echo   demo accounts  created by "npm run seed" in api/
echo   password       the SEED_PASSWORD you set when seeding
echo   ----------------------------------------
echo.
start "" http://localhost:3000
echo   You can close this window. Keep the three server windows open.
echo.
pause
