#!/usr/bin/env python3
"""Summarize baseline, dynamic and diagnostic GT ROI on the unchanged test set."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path

MODES = {
    "baseline": "results/04_roi/baseline",
    "dynamic_hard": "results/04_roi/hard",
    "dynamic_soft": "results/04_roi/soft",
    "gt_hard": "results/04_roi_gt/gt_hard",
    "gt_soft": "results/04_roi_gt/gt_soft",
}

def write(path, rows):
    if not rows:return
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def train(summary):
    return next(x for x in summary["classes"] if x["class_name"]=="train")

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument("--output",type=Path);p.add_argument("--force",action="store_true");a=p.parse_args()
    root=a.root.resolve();out=(a.output or root/"reports/04_roi_gt").resolve()
    if out.exists() and any(out.iterdir()) and not a.force:raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True,exist_ok=True);metrics={};roi={};fixed={}
    for mode,relative in MODES.items():
        base=root/relative;metrics[mode]=json.loads((base/"metrics/metrics.json").read_text(encoding="utf-8"));roi[mode]=json.loads((base/"roi_summary.json").read_text(encoding="utf-8"))
        path=base/"fixed_threshold.json"
        if path.is_file():fixed[mode]=json.loads(path.read_text(encoding="utf-8"))
    counts={mode:int(value["combined"]["images"]) for mode,value in metrics.items()}
    if len(set(counts.values()))!=1:raise ValueError(f"Five modes use different image counts: {counts}")
    if next(iter(counts.values()))!=6439:raise ValueError(f"Expected unchanged 6439-image test set, got {counts}")
    base_train=train(metrics["baseline"]["combined"]);quality=[]
    for mode in MODES:
        summaries=[metrics[mode]["combined"],*metrics[mode]["scenarios"]]
        for summary in summaries:
            item=train(summary);scenario=summary.get("scenario","combined")
            base_summary=metrics["baseline"]["combined"] if scenario=="combined" else next(x for x in metrics["baseline"]["scenarios"] if x["scenario"]==scenario)
            base_item=train(base_summary)
            quality.append({"mode":mode,"scenario":scenario,"images":summary["images"],
                "precision_train":item["precision_at_best_f1_iou50"],"recall_train":item["recall_at_best_f1_iou50"],
                "ap50_train":item["ap50"],"ap50_95_train":item["ap50_95"],
                "map50_all":summary["map50"],"map50_95_all":summary["map50_95"],
                "ap50_train_change_pp":(item["ap50"]-base_item["ap50"])*100,
                "ap50_95_train_change_pp":(item["ap50_95"]-base_item["ap50_95"])*100})
    manifest=json.loads((root/"results/03_quantization/int8/benchmark/manifest.json").read_text(encoding="utf-8"));base_total=float(manifest["summary"]["total_performance_ms"]["mean"]);base_fps=1000/base_total;performance=[]
    for mode in MODES:
        overhead=0.0 if mode=="baseline" else float(roi[mode]["roi_time_ms"]["mean"]);total=base_total+overhead;fps=1000/total
        performance.append({"mode":mode,"images":roi[mode]["images"],"roi_mean_ms":overhead,
            "roi_median_ms":0.0 if mode=="baseline" else roi[mode]["roi_time_ms"]["median"],
            "roi_p95_ms":0.0 if mode=="baseline" else roi[mode]["roi_time_ms"]["p95"],
            "roi_p99_ms":0.0 if mode=="baseline" else roi[mode]["roi_time_ms"]["p99"],
            "baseline_total_mean_ms":base_total,"estimated_total_mean_ms":total,"estimated_fps":fps,
            "fps_change_percent":(fps/base_fps-1)*100,
            "images_without_rails_roi":roi[mode]["images_without_reliable_rails"],
            "missing_rails_fraction":roi[mode]["missing_rails_fraction"]})
    fixed_rows=[]
    for mode,payload in fixed.items():
        fixed_rows.append({"mode":mode,"scenario":"combined",**payload["combined"]})
        fixed_rows.extend({"mode":mode,**row} for row in payload["scenarios"])
    write(out/"summary_quality.csv",quality);write(out/"summary_performance.csv",performance);write(out/"summary_fixed_threshold.csv",fixed_rows)
    report={"experiment":"diagnostic_gt_roi","deployment_ready":False,"test_images":counts,
        "max_detections":300,"quality_delta_unit":"percentage points","performance":performance,
        "note":"GT ROI reads per-image test ground truth rails and is an oracle-style diagnostic upper bound, not an automatic deployment mode."}
    (out/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(out);return 0
if __name__=="__main__":raise SystemExit(main())
