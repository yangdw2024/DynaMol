# Dot-source before invoking Cargo, rustc, nvcc or GROMACS.
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if ($projectRoot -notmatch '^[DE]:\\') { throw 'Expected a D: or E: workspace' }
Set-Location -LiteralPath $projectRoot
$env:CARGO_TARGET_DIR = Join-Path $projectRoot '.cache\cargo_target'
$env:TEMP = Join-Path $projectRoot '.cache\tmp'
$env:TMP = $env:TEMP
$env:CUDA_CACHE_PATH = Join-Path $projectRoot '.cache\nv_compute'
foreach ($path in @($env:CARGO_TARGET_DIR, $env:TEMP, $env:CUDA_CACHE_PATH)) {
    [IO.Directory]::CreateDirectory($path) | Out-Null
}
foreach ($path in @($env:CARGO_HOME, $env:RUSTUP_HOME)) {
    if (!$path -or $path -notmatch '^[DE]:\\') { throw 'Set CARGO_HOME and RUSTUP_HOME on D: or E:' }
}
$env:CARGO_NET_OFFLINE = 'true'
$env:RUSTUP_NO_UPDATE_CHECK = '1'
$env:VSCMD_SKIP_SENDTELEMETRY = '1'
$clPath = (Get-Command cl.exe).Source
$compilerRoot = (Get-Item $clPath).Directory.Parent.Parent.Parent.Parent.Parent.Parent
$vcvars = Join-Path $compilerRoot.FullName 'Auxiliary\Build\vcvars64.bat'
if (!(Test-Path -LiteralPath $vcvars)) { throw "Cannot locate $vcvars" }
$settings = & cmd.exe /d /s /c ('call "{0}" >nul && set' -f $vcvars)
if ($LASTEXITCODE) { throw 'MSVC x64 environment initialization failed' }
foreach ($line in $settings) {
    if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process') }
}
foreach ($name in 'TEMP','TMP','CARGO_TARGET_DIR','CUDA_CACHE_PATH') {
    if ([Environment]::GetEnvironmentVariable($name) -notmatch '^[DE]:\\') { throw "Unsafe path in $name" }
}
if ((Get-Command link.exe).Source -ne (Join-Path (Split-Path (Get-Command cl.exe).Source) 'link.exe')) {
    throw 'The Microsoft x64 linker must precede other link.exe tools'
}
