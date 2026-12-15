param(
    [string]$Board = "pi@192.168.3.72",
    [string]$RemoteRoot = "/home/pi/rk3588_yolov8s_research",
    [string]$Destination = (Join-Path $PSScriptRoot "..\results\board_copy")
)
$ErrorActionPreference = "Stop"
if (Test-Path -LiteralPath $Destination) { throw "Destination already exists; choose a new path: $Destination" }
New-Item -ItemType Directory -Path $Destination | Out-Null
scp -r "${Board}:${RemoteRoot}/results/03_resolution" $Destination
if ($LASTEXITCODE -ne 0) { throw "Result download failed; partial data is preserved at $Destination" }
scp -r "${Board}:${RemoteRoot}/logs" $Destination
if ($LASTEXITCODE -ne 0) { throw "Log download failed; results are preserved at $Destination" }
Write-Host "Downloaded to $Destination"
