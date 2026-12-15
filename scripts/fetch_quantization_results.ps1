param(
    [string]$Board="pi@192.168.3.72",
    [string]$RemoteRoot="/home/pi/rk3588_yolov8s_research",
    [string]$Destination=(Join-Path $PSScriptRoot "..\results\board_quantization_copy")
)
$ErrorActionPreference="Stop"
if(Test-Path -LiteralPath $Destination){throw "Destination exists: $Destination"}
New-Item -ItemType Directory -Path $Destination|Out-Null
scp -r "${Board}:${RemoteRoot}/results/03_quantization" $Destination
if($LASTEXITCODE -ne 0){throw "Download failed; partial copy preserved at $Destination"}
scp -r "${Board}:${RemoteRoot}/logs" $Destination
if($LASTEXITCODE -ne 0){throw "Log download failed; result copy preserved"}
Write-Host "Downloaded to $Destination"
