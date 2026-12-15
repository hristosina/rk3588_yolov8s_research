param([string]$Board="pi@192.168.3.72",[string]$RemoteRoot="/home/pi/rk3588_yolov8s_research")
$ErrorActionPreference="Stop";$Root=(Resolve-Path (Join-Path $PSScriptRoot "..")).Path
ssh $Board "mkdir -p '$RemoteRoot'"
if ($LASTEXITCODE -ne 0) {throw "Cannot prepare remote root"}
foreach($name in @("core","configs","scripts","tools","docs","experiments")){scp -r (Join-Path $Root $name) "${Board}:${RemoteRoot}/";if ($LASTEXITCODE -ne 0) {throw "Upload failed: $name"}}
foreach($name in @("README.md","requirements.txt","RESEARCH_LOG.md","SOURCES.md","AGENTS.md")){scp (Join-Path $Root $name) "${Board}:${RemoteRoot}/";if ($LASTEXITCODE -ne 0) {throw "Upload failed: $name"}}
ssh $Board "chmod +x '$RemoteRoot'/scripts/*.sh && bash -n '$RemoteRoot'/scripts/*.sh"
if ($LASTEXITCODE -ne 0) {throw "Remote shell validation failed"}
Write-Host "Preprocessing code uploaded; models, dataset and prior results were not touched."
