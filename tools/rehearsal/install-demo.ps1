param(
    [string]$Adb = 'adb',
    [string]$Serial,
    [string]$ManualPdf,
    [string]$Kit = $PSScriptRoot
)
$ErrorActionPreference = 'Stop'
$package = 'org.ppriboo.yaneodo.rehearsal'
$apk = Join-Path $Kit 'riboo-demo.apk'
$photos = Join-Path $Kit 'photos'
if (!(Test-Path -LiteralPath $apk -PathType Leaf)) { throw 'Place the script beside riboo-demo.apk or specify -Kit.' }
$samples = @(1..7 | ForEach-Object { Join-Path $photos ('riboo-{0:d2}.jpg' -f $_) })
foreach ($sample in $samples) {
    if (!(Test-Path -LiteralPath $sample -PathType Leaf)) { throw 'The seven rehearsal photos are required.' }
}
if ($ManualPdf) {
    $algorithm = [Security.Cryptography.SHA256]::Create()
    $stream = [IO.File]::OpenRead((Resolve-Path -LiteralPath $ManualPdf).Path)
    try { $digest = [BitConverter]::ToString($algorithm.ComputeHash($stream)).Replace('-', '') }
    finally { $stream.Dispose(); $algorithm.Dispose() }
    if ($digest -ne 'A2606BFAE30236C3ADFEB0FE20B1E4C287C90EB8D4F76C4EE4396C43EC4B4621') {
        throw 'Use the official 31146 booklet 6497655.pdf.'
    }
}
if (!$Serial) {
    $ready = @(& $Adb devices | ForEach-Object { if ($_ -match '^(\S+)\s+device$') { $Matches[1] } })
    if ($ready.Count -ne 1) { throw 'Connect one authorized Android device or specify -Serial.' }
    $Serial = $ready[0]
}
function Invoke-Device ([string[]]$Arguments) {
    & $Adb -s $Serial @Arguments | Out-Null
    if ($LASTEXITCODE -ne 0) { throw ('ADB did not finish: ' + $Arguments[0]) }
}
Invoke-Device @('install','-r',$apk)
$album='/sdcard/Pictures/RibooDemo'
Invoke-Device @('shell','mkdir','-p',$album)
foreach ($sample in $samples) {
    $remote=$album+'/'+[IO.Path]::GetFileName($sample)
    Invoke-Device @('push',$sample,$remote)
    Invoke-Device @('shell','am','broadcast','-a','android.intent.action.MEDIA_SCANNER_SCAN_FILE','-d',('file://'+$remote))
}
if ($ManualPdf) {
    $cache='/sdcard/Android/data/'+$package+'/cache'
    Invoke-Device @('shell','mkdir','-p',$cache)
    Invoke-Device @('push',$ManualPdf,($cache+'/31146-6497655.pdf'))
}
Invoke-Device @('shell','am','start','-n',($package+'/com.unity3d.player.UnityPlayerActivity'))
Write-Output 'Rehearsal APK and 7 gallery photos installed. Album: RibooDemo.'
