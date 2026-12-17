$ErrorActionPreference = 'Stop'
$target = Join-Path $PSScriptRoot 'RIBOO-v100.apk'
$sha = 'bd21a09e2a92b35ceac186c9711c7d722ceb9fcf564ef9a0dd293ace327b9b6d'
if (!(Test-Path -LiteralPath $target)) {
    $temp = $target + '.pending'
    $stream = [IO.File]::Open($temp, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write)
    try {
        foreach ($n in 1..5) {
            $src = [IO.File]::OpenRead((Join-Path $PSScriptRoot ('RIBOO-v100.{0:D2}.part' -f $n)))
            try { $src.CopyTo($stream) } finally { $src.Dispose() }
        }
    } finally { $stream.Dispose() }
    if ((Get-FileHash -LiteralPath $temp -Algorithm SHA256).Hash -ne $sha) { throw 'Corrupt download, check all five parts.' }
    [IO.File]::Move($temp, $target)
}
if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $sha) { throw 'Existing APK has a different hash. Check the destination.' }
Write-Output 'RIBOO-v100.apk verified'
