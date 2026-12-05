param(
    [Parameter(Mandatory)][string]$StartUsn,
    [Parameter(Mandatory)][string]$JournalId,
    [string]$EvidenceCsv
)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
# Inspect the calling process's actual build paths. Running vcvars here can
# mask a misconfigured parent and grow PATH on each in-process storage check.
$paths = [ordered]@{}
foreach ($name in 'CARGO_TARGET_DIR','TEMP','TMP','CUDA_CACHE_PATH','CARGO_HOME','RUSTUP_HOME') {
    $value = [Environment]::GetEnvironmentVariable($name)
    if ($value -notmatch '^[DE]:\\') { throw "Unexpected $name path; initialize scripts/enter-build.ps1 before running checks" }
    $paths[$name] = $value
}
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
$matchedRecords = [Collections.Generic.List[object]]::new()
$retained = [Collections.Generic.List[string]]::new()
$events = 0
$columns = $false
$csvHeader = $null
$signature = '(?i)\.(rlib|rmeta|obj|pdb|cubin|fatbin|ptx|tpr|edr|trr|xtc)$|^(tmpxft_|dynamol|native[-_]stencil|smoke\.(exe|lib|exp|dll)$|target$|cargo_target$|nv_compute$|gromacs-2026\.3-double$|gmx_d$)'
if ($start -lt $end) {
    & fsutil usn readjournal C: csv "startusn=$StartUsn" | ForEach-Object {
    if ($_ -like 'Usn,File name,*') {
        $columns = $true
        $csvHeader = $_
        $retained.Add($_)
    }
    elseif ($columns -and $_ -match '^(\d+),"([^"]+)",') {
        $usn = [uint64]$Matches[1]
        $file = $Matches[2]
        if ($usn -lt $end) {
            $events++
            $retained.Add($_)
            if ($file -match $signature) {
                [void]$names.Add($file)
                $record = @($csvHeader, $_) | ConvertFrom-Csv
                $matchedRecords.Add([ordered]@{
                    usn=$usn; file_name=$file; reason=$record.Reason;
                    timestamp=$record.'Time stamp'; file_id=$record.'File ID';
                    parent_file_id=$record.'Parent file ID'
                })
            }
        }
    }
    }
    if ($LASTEXITCODE -or !$columns) { throw 'Journal scan incomplete' }
}
if ($EvidenceCsv) {
    $evidencePath = [IO.Path]::GetFullPath($EvidenceCsv)
    $cachePrefix = [IO.Path]::GetFullPath((Join-Path $projectRoot '.cache')) + '\'
    if (!$evidencePath.StartsWith($cachePrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'USN evidence must be retained within the workspace cache'
    }
    if ($retained.Count) {
        $retained | Set-Content -LiteralPath $evidencePath -Encoding utf8
    } else {
        # Equal, verified USN anchors delimit a valid interval without records.
        [IO.File]::WriteAllText($evidencePath, '')
    }
}
$prefetchQuery = (& fsutil file queryfileid (Join-Path $env:windir 'Prefetch')) -join ' '
$prefetchId = if (!$LASTEXITCODE -and $prefetchQuery -match '0x([0-9a-fA-F]{32})') {
    $Matches[1].ToLowerInvariant()
} else { '' }
$prefetch = @($names | Where-Object {
    $fileName = $_
    $records = @($matchedRecords | Where-Object { $_.file_name -eq $fileName })
    $fileName -like '*.pf' -and $prefetchId -and
        @($records | Where-Object { $_.parent_file_id.ToLowerInvariant() -ne $prefetchId }).Count -eq 0
} | Sort-Object)
$others = @($names | Where-Object { $_ -notin $prefetch } | Sort-Object)
[ordered]@{journal_id=$JournalId; start_usn=$start; end_usn=$end; records=$events;
           matching_file_names=@($names | Sort-Object); matching_records=$matchedRecords.ToArray();
           windows_prefetch=$prefetch; other_matches=$others; locations=$paths; evidence_csv=$EvidenceCsv;
           scope='C: NTFS known build and trajectory names, no process attribution'} | ConvertTo-Json -Depth 5
if ($others.Count) { exit 1 }
