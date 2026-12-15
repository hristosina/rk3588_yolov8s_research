param(
    [string]$DatasetRoot="D:\study\diplom\Railways_v3.yolov8",
    [string]$PreparingRoot="D:\study\diplom\rk3588\rknn_converter",
    [string]$ResearchRoot="D:\study\diplom\rk3588_yolov8s_research",
    [string]$Python="D:\study\diplom\railways\marking\venv310\Scripts\python.exe",
    [string]$Vm="kristina@127.0.0.1",
    [int]$Port=2222,
    [int]$Count=300,
    [int]$Seed=20261214
)
$ErrorActionPreference="Stop"
$Name="yolov8s_512_seed$Seed"
$Output=Join-Path $PreparingRoot "calibration\$Name"
$Manifest=Join-Path $Output "manifest.json"
$RemoteRoot="/home/kristina/rk3588_model_preparing"

foreach($Path in @($Python,(Join-Path $DatasetRoot "train\images"),(Join-Path $DatasetRoot "train\labels"),(Join-Path $PreparingRoot "tools\build_calibration_set.py"))){
    if(-not (Test-Path -LiteralPath $Path)){throw "Required path not found: $Path"}
}

if(Test-Path -LiteralPath $Manifest){
    $Data=Get-Content -LiteralPath $Manifest -Raw|ConvertFrom-Json
    if([int]$Data.statistics.selected_images -ne $Count){throw "Existing manifest has $($Data.statistics.selected_images) images, expected $Count"}
    Write-Host "Calibration already complete: $Output"
} elseif(Test-Path -LiteralPath $Output){
    throw "Partial calibration directory preserved: $Output. Rename it before retry."
} else {
    & $Python (Join-Path $PreparingRoot "tools\build_calibration_set.py") `
      --images (Join-Path $DatasetRoot "train\images") `
      --labels (Join-Path $DatasetRoot "train\labels") `
      --output $Output --count $Count --seed $Seed
    if($LASTEXITCODE -ne 0){throw "Calibration selection failed; output preserved"}
}

$Report=Join-Path $ResearchRoot "experiments\03_quantization\calibration"
New-Item -ItemType Directory -Force -Path $Report|Out-Null
foreach($File in @("manifest.json","statistics.json","selected_images.csv","dataset.txt")){
    Copy-Item -LiteralPath (Join-Path $Output $File) -Destination $Report -Force
}

$Remote="$RemoteRoot/calibration/$Name"
$State=(& ssh -p $Port $Vm "if test -f '$Remote/manifest.json'; then echo COMPLETE; elif test -e '$Remote'; then echo PARTIAL; else echo ABSENT; fi").Trim()
if($LASTEXITCODE -ne 0){throw "Cannot query Ubuntu VM"}
if($State -eq "PARTIAL"){throw "Partial VM directory preserved: $Remote"}
if($State -eq "ABSENT"){
    ssh -p $Port $Vm "mkdir -p '$RemoteRoot/calibration'"
    if($LASTEXITCODE -ne 0){throw "Cannot prepare VM calibration directory"}
    scp -P $Port -r $Output "${Vm}:$RemoteRoot/calibration/"
    if($LASTEXITCODE -ne 0){throw "Upload interrupted; partial VM directory preserved"}
} else {
    Write-Host "Calibration already present in VM: $Remote"
}
$RemoteCount=(& ssh -p $Port $Vm "grep -cvE '^[[:space:]]*(#|$)' '$Remote/dataset.txt'").Trim()
if($LASTEXITCODE -ne 0 -or [int]$RemoteCount -ne $Count){throw "VM calibration verification failed: $RemoteCount"}
Write-Host "VM calibration ready: $RemoteCount images"
Write-Host "Next command in Ubuntu VM: cd $RemoteRoot && ./yolov8s/build_int8_512.sh"
