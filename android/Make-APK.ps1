$ErrorActionPreference = 'Stop'
$target = Join-Path $PSScriptRoot 'RIBOO-v96.apk'
$sha = 'c614f9211e3c1d14e4c571aa834c8ac01b5d7c69a41da879d764f4a07a0bbae3'
if (!(Test-Path -LiteralPath $target)) {
    $temp = $target + '.pending'
    $stream = [IO.File]::Open($temp, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write)
    try {
        foreach ($n in 1..5) {
            $src = [IO.File]::OpenRead((Join-Path $PSScriptRoot ('RIBOO-v96.{0:D2}.part' -f $n)))
            try { $src.CopyTo($stream) } finally { $src.Dispose() }
        }
    } finally { $stream.Dispose() }
    if ((Get-FileHash -LiteralPath $temp -Algorithm SHA256).Hash -ne $sha) { throw 'Corrupt download, check all five parts.' }
    [IO.File]::Move($temp, $target)
}
if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $sha) { throw 'Existing APK has a different hash. Check the destination.' }
Write-Output 'RIBOO-v96.apk verified'
