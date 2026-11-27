param(
    [Parameter(Mandatory)][string]$Snapshot,
    [Parameter(Mandatory)][string]$Destination
)
$ErrorActionPreference = 'Stop'
$snapshotRoot = (Resolve-Path -LiteralPath $Snapshot).Path
$destinationRoot = [IO.Path]::GetFullPath($Destination)
if ($snapshotRoot -notmatch '^[DE]:\\' -or $destinationRoot -notmatch '^[DE]:\\') {
    throw 'Snapshot and restore candidate must be on D: or E:'
}
if (Test-Path -LiteralPath $destinationRoot) { throw 'Restore destination must be a new directory' }
$beforeRoot = (Resolve-Path -LiteralPath (Join-Path $snapshotRoot 'before')).Path + '\'
$destinationPrefix = $destinationRoot.TrimEnd('\') + '\'
$manifest = @(Get-Content -LiteralPath (Join-Path $snapshotRoot 'before-manifest.json') -Raw | ConvertFrom-Json)
if (!$manifest.Count) { throw 'Empty snapshot manifest' }
$seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
$files = foreach ($entry in $manifest) {
    if (!$entry.path -or $entry.sha256 -notmatch '^[0-9a-fA-F]{64}$' -or !$seen.Add($entry.path)) {
        throw 'Invalid or duplicate snapshot entry'
    }
    $source = [IO.Path]::GetFullPath((Join-Path $beforeRoot $entry.path))
    $target = [IO.Path]::GetFullPath((Join-Path $destinationRoot $entry.path))
    if (!$source.StartsWith($beforeRoot, [StringComparison]::OrdinalIgnoreCase) -or
        !$target.StartsWith($destinationPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Snapshot entry escapes its directory'
    }
    if ((Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash -ne $entry.sha256) {
        throw "Snapshot hash mismatch: $($entry.path)"
    }
    [pscustomobject]@{path=$entry.path; source=$source; target=$target; sha256=$entry.sha256}
}
[IO.Directory]::CreateDirectory($destinationRoot) | Out-Null
foreach ($entry in $files) {
    [IO.Directory]::CreateDirectory((Split-Path -Parent $entry.target)) | Out-Null
    Copy-Item -LiteralPath $entry.source -Destination $entry.target
    if ((Get-FileHash -LiteralPath $entry.target -Algorithm SHA256).Hash -ne $entry.sha256) {
        throw "Restored hash mismatch; candidate retained: $($entry.path)"
    }
}
$result = [ordered]@{snapshot=$snapshotRoot; candidate=$destinationRoot; files=$files.Count;
                     all_sha256_equal=$true; originals_overwritten=$false}
$json = $result | ConvertTo-Json
$json | Set-Content -LiteralPath (Join-Path $destinationRoot 'restore-result.json') -Encoding utf8
$json
