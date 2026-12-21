@echo off
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "ROOT_DIR=%%~fI"
set "BUILD_DIR=%ROOT_DIR%\build"

set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
set "NINJA_DIR=C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
set "CUDA_BIN=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin"

call "%VCVARS%"
if errorlevel 1 exit /b 1

set "PATH=%NINJA_DIR%;%CUDA_BIN%;%PATH%"
set "CUDACXX=%CUDA_BIN%\nvcc.exe"

cmake -S "%ROOT_DIR%" -B "%BUILD_DIR%" -G Ninja ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_C_COMPILER=cl ^
    -DCMAKE_CXX_COMPILER=cl ^
    -DCMAKE_CUDA_COMPILER="%CUDA_BIN%\nvcc.exe" ^
    -DCMAKE_CUDA_ARCHITECTURES="86;89"
if errorlevel 1 exit /b 1

cmake --build "%BUILD_DIR%" -j 16
if errorlevel 1 exit /b 1

echo [NINE-Core] Native tools built cleanly in %BUILD_DIR%\bin
endlocal
