@echo off
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "ROOT_DIR=%%~fI"
set "LLAMA_SRC=%ROOT_DIR%\third_party\llama.cpp"
set "BUILD_DIR=%ROOT_DIR%\build-upstream"

set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
set "NINJA_DIR=C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
set "CUDA_BIN=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin"

if not exist "%VCVARS%" (
    echo [ERROR] VS2022 vcvars64.bat not found at %VCVARS%
    exit /b 1
)

call "%VCVARS%"
if errorlevel 1 exit /b 1

set "PATH=%NINJA_DIR%;%CUDA_BIN%;%PATH%"
set "CUDACXX=%CUDA_BIN%\nvcc.exe"

echo [NINE-Core] Configuring upstream llama.cpp (sm_86;sm_89 + FA Q4_1)...
cmake -S "%LLAMA_SRC%" -B "%BUILD_DIR%" -G Ninja ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_C_COMPILER=cl ^
    -DCMAKE_CXX_COMPILER=cl ^
    -DCMAKE_C_FLAGS_RELEASE="/O2 /Ob2 /DNDEBUG /MD" ^
    -DCMAKE_CXX_FLAGS_RELEASE="/O2 /Ob2 /DNDEBUG /MD /EHsc" ^
    -DCMAKE_CUDA_COMPILER="%CUDA_BIN%\nvcc.exe" ^
    -DCMAKE_CUDA_ARCHITECTURES="86;89" ^
    -DGGML_CUDA=ON ^
    -DGGML_CUDA_FA=ON ^
    -DGGML_CUDA_FA_QUANTS="f16-f16;bf16-bf16;q4_0-q4_0;q4_1-q4_1;q8_0-q8_0" ^
    -DGGML_CUDA_GRAPHS=ON ^
    -DGGML_AVX2=ON ^
    -DGGML_FMA=ON ^
    -DGGML_F16C=ON ^
    -DGGML_AVX_VNNI=ON ^
    -DLLAMA_BUILD_TESTS=OFF ^
    -DLLAMA_BUILD_EXAMPLES=OFF ^
    -DLLAMA_BUILD_SERVER=ON ^
    -DLLAMA_BUILD_TOOLS=ON ^
    -DLLAMA_CURL=OFF ^
    -DLLAMA_OPENSSL=OFF
if errorlevel 1 exit /b 1

echo [NINE-Core] Building llama-server, llama-bench, llama-cli, llama-perplexity...
cmake --build "%BUILD_DIR%" --target llama-server llama-bench llama-cli llama-perplexity -j 20
if errorlevel 1 exit /b 1

echo [NINE-Core] Upstream build succeeded: %BUILD_DIR%\bin
endlocal
