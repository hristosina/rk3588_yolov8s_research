param(
    [string]$Board="pi@192.168.3.72",
    [string]$RemoteRoot="/home/pi/rk3588_yolov8s_research",
    [Parameter(Mandatory=$true)][string]$ModelInt8
)
$ErrorActionPreference="Stop"
$Root=(Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ModelInt8=(Resolve-Path -LiteralPath $ModelInt8).Path
ssh $Board "mkdir -p '$RemoteRoot'/models '$RemoteRoot'/results/03_quantization '$RemoteRoot'/logs"
if($LASTEXITCODE -ne 0){throw "Cannot prepare RK3588 directory"}
foreach($Name in @("core","configs","scripts","tools","docs","experiments")){
    scp -r (Join-Path $Root $Name) "${Board}:${RemoteRoot}/"
    if($LASTEXITCODE -ne 0){throw "Upload failed: $Name"}
}
foreach($Name in @("README.md","requirements.txt","RESEARCH_LOG.md","SOURCES.md","AGENTS.md")){
    scp (Join-Path $Root $Name) "${Board}:${RemoteRoot}/"
    if($LASTEXITCODE -ne 0){throw "Upload failed: $Name"}
}
scp $ModelInt8 "${Board}:${RemoteRoot}/models/yolov8s_Railways_v3_512_int8.rknn"
if($LASTEXITCODE -ne 0){throw "INT8 model upload failed"}
ssh $Board "chmod +x '$RemoteRoot'/scripts/*.sh && sha256sum '$RemoteRoot'/models/yolov8s_Railways_v3_512_int8.rknn"
if($LASTEXITCODE -ne 0){throw "Remote verification failed"}
Write-Host "Quantization code and INT8 model uploaded"
