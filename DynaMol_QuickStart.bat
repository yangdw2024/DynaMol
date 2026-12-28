@echo off
setlocal
title DynaMol MD ^& OPV Transport Engine
cd /d "%~dp0"
set "DYNAMOL_EXE="
if exist "%~dp0dynamol.exe" (
  set "DYNAMOL_EXE=%~dp0dynamol.exe"
) else if exist "%~dp0.cache\cargo_target\release\dynamol.exe" (
  set "DYNAMOL_EXE=%~dp0.cache\cargo_target\release\dynamol.exe"
) else if exist "%~dp0.cache\cargo-target\release\dynamol.exe" (
  set "DYNAMOL_EXE=%~dp0.cache\cargo-target\release\dynamol.exe"
) else if exist "%~dp0target\release\dynamol.exe" (
  set "DYNAMOL_EXE=%~dp0target\release\dynamol.exe"
)
if "%DYNAMOL_EXE%"=="" (
  where dynamol.exe >nul 2>nul && set "DYNAMOL_EXE=dynamol.exe"
)
if "%DYNAMOL_EXE%"=="" (
  echo [DynaMol] No prebuilt dynamol.exe found next to this script.
  echo   - Release ZIP users: keep dynamol.exe in the same folder as DynaMol_QuickStart.bat
  echo   - Source developers: run "cargo build --release -p dynamol-cli --features cuda" first
  pause
  exit /b 1
)
for %%I in ("%DYNAMOL_EXE%") do set "PATH=%%~dpI;%PATH%"
if not "%~1"=="" (
  "%DYNAMOL_EXE%" %*
  exit /b %ERRORLEVEL%
)
"%DYNAMOL_EXE%" doctor
echo.
echo ========================================================================
echo   DynaMol Ready! Try typing any of these commands below:
echo     dynamol demo              ^(5-second zero-file MD + CSV demo^)
echo     dynamol init my_first_md  ^(create editable .gro/.top/.mdp templates^)
echo     dynamol run --help        ^(view all MD simulation flags^)
echo     start docs\manual.html    ^(open searchable Chinese user manual^)
echo ========================================================================
echo.
cmd /k
