. (Join-Path $PSScriptRoot '..\..\scripts\enter-build.ps1')
$build = Join-Path $projectRoot '.cache\runs\cuda-smoke'
[IO.Directory]::CreateDirectory($build) | Out-Null
Push-Location $build
try {
    & nvcc -arch=sm_120 -Werror all-warnings -Xcompiler '/WX,/MD,/utf-8' --lib (Join-Path $PSScriptRoot 'add.cu') -o smoke.lib
    if ($LASTEXITCODE) { throw 'nvcc build failed' }
    & rustc -Dwarnings --edition 2024 (Join-Path $PSScriptRoot 'main.rs') -L "native=$build" -L "native=$env:CUDA_PATH\lib\x64" -l static=smoke -l dylib=cudart -o smoke.exe
    if ($LASTEXITCODE) { throw 'Rust FFI link failed' }
    & .\smoke.exe
    if ($LASTEXITCODE) { throw 'GPU verification failed' }
} finally { Pop-Location }
