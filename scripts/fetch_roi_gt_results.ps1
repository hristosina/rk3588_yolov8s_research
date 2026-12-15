param([string]$Board="pi@192.168.3.72",[string]$RemoteRoot="/home/pi/rk3588_yolov8s_research",[string]$Destination=(Join-Path $PSScriptRoot "..\results\board_roi_gt_copy"))
$ErrorActionPreference="Stop"
if(Test-Path -LiteralPath $Destination){throw "Destination exists: $Destination"}
New-Item -ItemType Directory -Path "$Destination/results","$Destination/reports","$Destination/logs"|Out-Null
scp -r "${Board}:${RemoteRoot}/results/04_roi_gt" "$Destination/results"
if($LASTEXITCODE-ne 0){throw "Result download failed; partial copy preserved"}
scp -r "${Board}:${RemoteRoot}/reports/04_roi_gt" "$Destination/reports"
if($LASTEXITCODE-ne 0){throw "Report download failed; results preserved"}
scp "${Board}:${RemoteRoot}/logs/roi_gt_*.log" "$Destination/logs"
scp "${Board}:${RemoteRoot}/06_ROI_GT_THESIS_DATA.zip" "$Destination/"
if($LASTEXITCODE-ne 0){throw "Archive download failed; results preserved"}
Write-Host "Downloaded to $Destination"
