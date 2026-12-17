$ErrorActionPreference = 'Stop'
$target = Join-Path $PSScriptRoot 'RIBOO-v99.apk'
$sha = '74b7202f1a0d5e13e0ff540ec705b7b2a43dc10089a6b053525d81e3f293e24f'
if (!(Test-Path -LiteralPath $target)) {
    $temp = $target + '.pending'
    $stream = [IO.File]::Open($temp, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write)
    try {
        foreach ($n in 1..5) {
            $src = [IO.File]::OpenRead((Join-Path $PSScriptRoot ('RIBOO-v99.{0:D2}.part' -f $n)))
            try { $src.CopyTo($stream) } finally { $src.Dispose() }
        }
    } finally { $stream.Dispose() }
    if ((Get-FileHash -LiteralPath $temp -Algorithm SHA256).Hash -ne $sha) { throw 'Corrupt download, check all five parts.' }
    [IO.File]::Move($temp, $target)
}
if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $sha) { throw 'Existing APK has a different hash. Check the destination.' }
Write-Output 'RIBOO-v99.apk verified'
