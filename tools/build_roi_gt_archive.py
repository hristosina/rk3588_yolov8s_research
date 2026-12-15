#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,zipfile
from pathlib import Path
FORBIDDEN={".rknn",".onnx",".pt",".pth",".npy",".npz",".bin"};COMPACT={"metrics.json","metrics_summary.csv","class_metrics.csv","group_metrics.csv","pr_curves.csv","roi_summary.json","fixed_threshold.json"}
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument("--output",type=Path);p.add_argument("--force",action="store_true");a=p.parse_args();root=a.root.resolve();out=(a.output or root/"06_ROI_GT_THESIS_DATA.zip").resolve()
    if out.exists() and not a.force:raise FileExistsError(f"Refusing to overwrite {out}")
    required=("reports/04_roi_gt/summary.json","reports/04_roi_gt/summary_quality.csv",
        "results/04_roi/baseline/metrics/metrics.json","results/04_roi/hard/metrics/metrics.json",
        "results/04_roi/soft/metrics/metrics.json","results/04_roi_gt/gt_hard/metrics/metrics.json",
        "results/04_roi_gt/gt_soft/metrics/metrics.json","results/04_roi_gt/comparisons/index.json")
    missing=[name for name in required if not (root/name).is_file()]
    if missing:raise FileNotFoundError("Cannot build complete archive; missing: "+", ".join(missing))
    selected=("README.md","RESEARCH_LOG.md","SOURCES.md","AGENTS.md","requirements.txt",
        "configs/roi_train_dynamic.json","configs/roi_train_gt.json",
        "core/roi.py","core/evaluate_predictions.py","core/dataset_coco.py",
        "experiments/04_roi/README.md","docs/ROI_PROTOCOL.md","docs/RUNBOOK_ROI.md","docs/RUNBOOK_ROI_GT.md",
        "tools/apply_roi.py","tools/analyze_roi_fixed_threshold.py","tools/summarize_roi.py","tools/summarize_roi_gt.py",
        "tools/visualize_roi_gt.py","tools/check_roi.py","tools/build_roi_gt_archive.py",
        "scripts/run_roi_gt_quality.sh","scripts/build_roi_gt_visuals.sh","scripts/upload_roi_gt_code.ps1","scripts/fetch_roi_gt_results.ps1")
    files=[root/name for name in selected if (root/name).is_file()]
    for folder in ("reports/04_roi","reports/04_roi_gt"):
        d=root/folder
        if d.is_dir():files += [x for x in d.rglob("*") if x.is_file()]
    for result_dir in (root/"results/04_roi",root/"results/04_roi_gt"):
        if result_dir.is_dir():files += [x for x in result_dir.rglob("*") if x.is_file() and x.name in COMPACT]
    comparison_dir=root/"results/04_roi_gt/comparisons"
    if comparison_dir.is_dir():
        index=comparison_dir/"index.json"
        if index.is_file():files.append(index)
        files += sorted(comparison_dir.glob("*.jpg"))[:5]
    files=sorted(set(x for x in files if x.suffix.lower() not in FORBIDDEN|{".log"} and x.name not in {"predictions.jsonl","decisions.jsonl"}))
    manifest=[]
    with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for path in files:
            data=path.read_bytes();name=path.relative_to(root).as_posix();archive.writestr(name,data);manifest.append({"path":name,"size":len(data),"sha256":hashlib.sha256(data).hexdigest()})
        archive.writestr("ARCHIVE_MANIFEST.json",json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    print(f"Created {out} ({out.stat().st_size} bytes, {len(files)} source files)");return 0
if __name__=="__main__":raise SystemExit(main())
