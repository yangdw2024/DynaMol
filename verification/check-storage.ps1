param(
    [Parameter(Mandatory)][string]$StartUsn,
    [Parameter(Mandatory)][string]$JournalId
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\scripts\enter-build.ps1')
# NTFS USN records have file names and file IDs, but no originating process ID.
$header = (& fsutil usn queryjournal C:) -join [Environment]::NewLine
if ($LASTEXITCODE) { throw 'Cannot read NTFS journal' }
function HeaderHex([string]$field) {
    $match = [regex]::Match($header, "(?m)^$field\s*:\s*(0x[0-9a-fA-F]+)")
    if (!$match.Success) { throw "USN header missing $field" }
    return $match.Groups[1].Value
}
if ((HeaderHex 'Usn Journal ID') -ne $JournalId) { throw 'NTFS journal replaced' }
$first = [Convert]::ToUInt64((HeaderHex 'First Usn'),16)
$start = [Convert]::ToUInt64($StartUsn,16)
$end = [Convert]::ToUInt64((HeaderHex 'Next Usn'),16)
if ($start -lt $first -or $start -gt $end) { throw 'Requested time interval unavailable' }

$names = [Collections.Generic.HashSet[string]]::new()
$events = 0
$columns = $false
$signature = '(?i)\.(rlib|rmeta|obj|pdb|cubin|fatbin|ptx|tpr|edr|trr|xtc)$|^(tmpxft_|dynamol|native[-_]stencil|smoke\.(exe|lib|exp|dll)$|target$|cargo_target$|nv_compute$|gromacs-2026\.3-double$|gmx_d$)'
& fsutil usn readjournal C: csv "startusn=$StartUsn" | ForEach-Object {
    if ($_ -like 'Usn,File name,*') { $columns = $true }
    elseif ($columns -and $_ -match '^(\d+),"([^"]+)",') {
        $usn = [uint64]$Matches[1]
        $file = $Matches[2]
        if ($usn -lt $end) {
            $events++
            if ($file -match $signature) { [void]$names.Add($file) }
        }
    }
}
if ($LASTEXITCODE -or !$columns) { throw 'Journal scan incomplete' }
$paths = [ordered]@{}
foreach ($name in 'CARGO_TARGET_DIR','TEMP','TMP','CUDA_CACHE_PATH','CARGO_HOME','RUSTUP_HOME') {
    $value = [Environment]::GetEnvironmentVariable($name)
    if ($value -notmatch '^[DE]:\\') { throw "Unexpected $name path" }
    $paths[$name] = $value
}
$prefetch = @($names | Where-Object {
    $_ -like '*.pf' -and (Test-Path -LiteralPath (Join-Path "$env:windir\Prefetch" $_))
} | Sort-Object)
$others = @($names | Where-Object { $_ -notin $prefetch } | Sort-Object)
[ordered]@{journal_id=$JournalId; start_usn=$start; end_usn=$end; records=$events;
           matching_file_names=@($names | Sort-Object); windows_prefetch=$prefetch; other_matches=$others; locations=$paths;
           scope='C: NTFS known build and trajectory names, no process attribution'} | ConvertTo-Json
if ($others.Count) { exit 1 }
