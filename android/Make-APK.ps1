$ErrorActionPreference = 'Stop'
$target = Join-Path $PSScriptRoot 'RIBOO-v95.apk'
$sha = '5e5464e7d76f3bb7bd893e8030e9bc20498347ce83cc04a7f74925bef45486f1'
if (!(Test-Path -LiteralPath $target)) {
    $temp = $target + '.pending'
    $stream = [IO.File]::Open($temp, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write)
    try {
        foreach ($n in 1..5) {
            $src = [IO.File]::OpenRead((Join-Path $PSScriptRoot ('RIBOO-v95.{0:D2}.part' -f $n)))
            try { $src.CopyTo($stream) } finally { $src.Dispose() }
        }
    } finally { $stream.Dispose() }
    if ((Get-FileHash -LiteralPath $temp -Algorithm SHA256).Hash -ne $sha) { throw 'Corrupt download, check all five parts.' }
    [IO.File]::Move($temp, $target)
}
if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $sha) { throw 'Existing APK has a different hash. Check the destination.' }
Write-Output 'RIBOO-v95.apk verified'
