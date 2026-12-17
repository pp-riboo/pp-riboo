$ErrorActionPreference = 'Stop'
$target = Join-Path $PSScriptRoot 'RIBOO-v98.apk'
$sha = 'fb9b79e3cb25600f21de66b11ec913e7afaa21ea196a6565977f91c47bb48895'
if (!(Test-Path -LiteralPath $target)) {
    $temp = $target + '.pending'
    $stream = [IO.File]::Open($temp, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write)
    try {
        foreach ($n in 1..5) {
            $src = [IO.File]::OpenRead((Join-Path $PSScriptRoot ('RIBOO-v98.{0:D2}.part' -f $n)))
            try { $src.CopyTo($stream) } finally { $src.Dispose() }
        }
    } finally { $stream.Dispose() }
    if ((Get-FileHash -LiteralPath $temp -Algorithm SHA256).Hash -ne $sha) { throw 'Corrupt download, check all five parts.' }
    [IO.File]::Move($temp, $target)
}
if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $sha) { throw 'Existing APK has a different hash. Check the destination.' }
Write-Output 'RIBOO-v98.apk verified'
