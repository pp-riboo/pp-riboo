$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
$target=Join-Path $PSScriptRoot 'Riboo-Team-v1'
if(Test-Path -LiteralPath $target){throw 'Riboo-Team-v1 exists. Use its launchers or choose a fresh checkout.'}
$archive=Join-Path $PSScriptRoot 'Riboo-Team-v1.zip'
if(!(Test-Path -LiteralPath $archive)){
    Write-Output 'Downloading the official preview from github.com/pp-riboo/pp-riboo ...'
    Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/pp-riboo/pp-riboo/releases/download/riboo-team-v1/Riboo-Team-v1.zip' -OutFile $archive -TimeoutSec 900
}
if((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne '2b7c6c1c41418b49468bf0044174e6e534a59b1bedd81ebc3797899b158aff4b'){throw 'SHA256 mismatch. Do not use this archive.'}
Expand-Archive -LiteralPath $archive -DestinationPath $target
Write-Output 'Verified. Open Riboo-Team-v1 and read START.md. Choose Run-Core.cmd or Run-Lite.cmd.'
