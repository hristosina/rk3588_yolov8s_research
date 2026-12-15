param([string]$Board="pi@192.168.3.72",[string]$RemoteRoot="/home/pi/rk3588_yolov8s_research")
$ErrorActionPreference="Stop";$Root=(Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$items=@("README.md","AGENTS.md","RESEARCH_LOG.md","SOURCES.md","core/roi.py","configs/roi_train_gt.json","experiments/04_roi/README.md","docs/ROI_PROTOCOL.md","docs/RUNBOOK_ROI_GT.md","tools/apply_roi.py","tools/check_roi.py","tools/summarize_roi_gt.py","tools/visualize_roi_gt.py","tools/build_roi_gt_archive.py","scripts/run_roi_gt_quality.sh","scripts/build_roi_gt_visuals.sh")
ssh $Board "mkdir -p '$RemoteRoot/core' '$RemoteRoot/configs' '$RemoteRoot/experiments/04_roi' '$RemoteRoot/docs' '$RemoteRoot/tools' '$RemoteRoot/scripts'"
if($LASTEXITCODE-ne 0){throw "Remote mkdir failed"}
foreach($item in $items){
  $source=Join-Path $Root $item
  $parent=[IO.Path]::GetDirectoryName($item)
  if([string]::IsNullOrEmpty($parent)){$parent="."}else{$parent=$parent.Replace('\','/')}
  scp $source "${Board}:${RemoteRoot}/${parent}/"
  if($LASTEXITCODE-ne 0){throw "Upload failed: $item"}
}
Write-Host "GT ROI code uploaded"
