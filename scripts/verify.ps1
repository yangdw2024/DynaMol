param(
    [string]$Gmx,
    [string]$Initial,
    [string]$WslDistro = 'Ubuntu'
)
. (Join-Path $PSScriptRoot 'enter-build.ps1')
$runner = Join-Path $projectRoot 'verification\run_suite.py'
$runnerArgs = @('-B', $runner, '--wsl-distro', $WslDistro)
if ($Gmx) { $runnerArgs += @('--gmx', $Gmx) }
if ($Initial) { $runnerArgs += @('--initial', $Initial) }
& python @runnerArgs
exit $LASTEXITCODE
