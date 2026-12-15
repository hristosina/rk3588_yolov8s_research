param(
    [string]$Board = "pi@192.168.3.72",
    [string]$RemoteRoot = "/home/pi/rk3588_yolov8s_research",
    [Parameter(Mandatory=$true)][string]$Model512,
    [Parameter(Mandatory=$true)][string]$Model640,
    [Parameter(Mandatory=$true)][string]$Model768
)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
foreach ($Path in @($Model512,$Model640,$Model768)) { if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { throw "File not found: $Path" } }
ssh $Board "mkdir -p '$RemoteRoot'/models '$RemoteRoot'/results '$RemoteRoot'/logs"
if ($LASTEXITCODE -ne 0) { throw "Cannot prepare remote directory" }
foreach ($Name in @("core","configs","scripts","tools","docs","experiments")) {
    scp -r (Join-Path $Root $Name) "${Board}:${RemoteRoot}/"
    if ($LASTEXITCODE -ne 0) { throw "Upload failed: $Name" }
}
foreach ($Name in @("README.md","requirements.txt","RESEARCH_LOG.md","SOURCES.md","AGENTS.md")) {
    scp (Join-Path $Root $Name) "${Board}:${RemoteRoot}/"
    if ($LASTEXITCODE -ne 0) { throw "Upload failed: $Name" }
}
scp $Model512 "${Board}:${RemoteRoot}/models/yolov8s_Railways_v3_512.rknn"
if ($LASTEXITCODE -ne 0) { throw "Upload failed: 512 model" }
scp $Model640 "${Board}:${RemoteRoot}/models/yolov8s_Railways_v3_640.rknn"
if ($LASTEXITCODE -ne 0) { throw "Upload failed: 640 model" }
scp $Model768 "${Board}:${RemoteRoot}/models/yolov8s_Railways_v3_768.rknn"
if ($LASTEXITCODE -ne 0) { throw "Upload failed: 768 model" }
ssh $Board "chmod +x '$RemoteRoot'/scripts/*.sh"
if ($LASTEXITCODE -ne 0) { throw "chmod failed" }
Write-Host "Upload complete: $Board`:$RemoteRoot"
