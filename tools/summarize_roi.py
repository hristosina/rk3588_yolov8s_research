#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,json
from pathlib import Path

def write(path,rows):
    if not rows:return
    with path.open("w",encoding="utf-8",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument("--output",type=Path);p.add_argument("--force",action="store_true");a=p.parse_args();root=a.root.resolve();out=(a.output or root/"reports/04_roi").resolve()
    if out.exists() and any(out.iterdir()) and not a.force:raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True,exist_ok=True);modes=("baseline","hard","soft");metrics={};roi={}
    for mode in modes:
        base=root/"results/04_roi"/mode;metrics[mode]=json.loads((base/"metrics/metrics.json").read_text(encoding="utf-8"));roi[mode]=json.loads((base/"roi_summary.json").read_text(encoding="utf-8"))
    quality=[]
    for mode in modes:
        combined=metrics[mode]["combined"];train=next(x for x in combined["classes"] if x["class_name"]=="train");base_train=next(x for x in metrics["baseline"]["combined"]["classes"] if x["class_name"]=="train")
        quality.append({"mode":mode,"scenario":"combined","precision_train":train["precision_at_best_f1_iou50"],"recall_train":train["recall_at_best_f1_iou50"],"ap50_train":train["ap50"],"ap50_95_train":train["ap50_95"],"map50_all":combined["map50"],"map50_95_all":combined["map50_95"],"ap50_train_change_pp":(train["ap50"]-base_train["ap50"])*100,"ap50_95_train_change_pp":(train["ap50_95"]-base_train["ap50_95"])*100})
        for scenario in metrics[mode]["scenarios"]:
            t=next(x for x in scenario["classes"] if x["class_name"]=="train");bt=next(x for x in next(s for s in metrics["baseline"]["scenarios"] if s["scenario"]==scenario["scenario"])["classes"] if x["class_name"]=="train")
            quality.append({"mode":mode,"scenario":scenario["scenario"],"precision_train":t["precision_at_best_f1_iou50"],"recall_train":t["recall_at_best_f1_iou50"],"ap50_train":t["ap50"],"ap50_95_train":t["ap50_95"],"map50_all":scenario["map50"],"map50_95_all":scenario["map50_95"],"ap50_train_change_pp":(t["ap50"]-bt["ap50"])*100,"ap50_95_train_change_pp":(t["ap50_95"]-bt["ap50_95"])*100})
    performance=[]
    manifest=json.loads((root/"results/03_quantization/int8/benchmark/manifest.json").read_text(encoding="utf-8"));base_total=float(manifest["summary"]["total_performance_ms"]["mean"])
    for mode in modes:
        overhead=0.0 if mode=="baseline" else float(roi[mode]["roi_time_ms"]["mean"]);total=base_total+overhead
        fps=1000/total;base_fps=1000/base_total
        performance.append({"mode":mode,"roi_mean_ms":overhead,"baseline_total_mean_ms":base_total,"estimated_total_mean_ms":total,"total_time_change_percent":(total/base_total-1)*100,"estimated_fps":fps,"fps_change_percent":(fps/base_fps-1)*100,"images_without_reliable_rails":roi[mode]["images_without_reliable_rails"],"missing_rails_fraction":roi[mode]["missing_rails_fraction"]})
    fixed=[]
    for mode in ("hard","soft"):
        path=root/"results/04_roi"/mode/"fixed_threshold.json"
        if path.is_file():fixed.append({"mode":mode,**json.loads(path.read_text(encoding="utf-8"))["combined"]})
    write(out/"summary_quality.csv",quality);write(out/"summary_performance.csv",performance);write(out/"summary_fixed_threshold.csv",fixed)
    (out/"summary.json").write_text(json.dumps({"max_detections":300,"quality_delta_unit":"percentage points","performance":performance},ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(out);return 0
if __name__=="__main__":raise SystemExit(main())
