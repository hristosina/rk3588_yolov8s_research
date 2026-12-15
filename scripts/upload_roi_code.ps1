param([string]$Board="pi@192.168.3.72",[string]$RemoteRoot="/home/pi/rk3588_yolov8s_research")
$ErrorActionPreference="Stop";$Root=(Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$items=@("core/roi.py","configs/roi_train_dynamic.json","configs/roi_train_static.json","configs/roi_static_regions.json","experiments/04_roi","docs/ROI_PROTOCOL.md","docs/RUNBOOK_ROI.md","tools/apply_roi.py","tools/analyze_roi_fixed_threshold.py","tools/summarize_roi.py","tools/build_static_rails_roi.py","tools/visualize_roi.py","tools/check_roi.py","tools/build_roi_archive.py","tools/import_roi_result.py","scripts/run_roi_quality.sh","scripts/build_roi_visuals.sh")
ssh $Board "mkdir -p '$RemoteRoot/core' '$RemoteRoot/configs' '$RemoteRoot/experiments/04_roi' '$RemoteRoot/docs' '$RemoteRoot/tools' '$RemoteRoot/scripts'"
if($LASTEXITCODE-ne 0){throw "Remote mkdir failed"}
foreach($item in $items){$source=Join-Path $Root $item;$parent=[IO.Path]::GetDirectoryName($item).Replace('\','/');scp -r $source "${Board}:${RemoteRoot}/${parent}/";if($LASTEXITCODE-ne 0){throw "Upload failed: $item"}}
Write-Host "ROI code uploaded"
