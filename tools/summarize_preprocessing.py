#!/usr/bin/env python3
"""Compare independent preprocessing methods with the completed 512 baseline."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path

METHODS=("baseline","gamma","clahe","dcp");STATS=("count","mean","min","max","median","std","p95","p99")
TIMERS=("enhancement_ms","standard_preprocess_ms","preprocess_ms","inference_ms","postprocess_performance_ms","postprocess_quality_ms","total_performance_ms")
def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def write_csv(path,rows):
    if not rows:return
    with path.open("w",encoding="utf-8",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def groups(metrics):
    path=metrics/"group_metrics.csv"
    if path.is_file():return read_csv(path)
    classes=read_csv(metrics/"class_metrics.csv");curves=read_csv(metrics/"pr_curves.csv");summaries={r["scenario"]:r for r in read_csv(metrics/"metrics_summary.csv")};rows=[]
    for scenario in sorted({r["scenario"] for r in classes}):
        source=[r for r in classes if r["scenario"]==scenario]
        for group,names in (("all_classes",{"person","rails","train","vehicle"}),("moving_objects_no_rails",{"person","train","vehicle"})):
            selected=[r for r in source if r["class_name"] in names];avg=lambda key:sum(float(r[key]) for r in selected)/len(selected)
            if group=="all_classes":precision=float(summaries[scenario]["precision_at_best_macro_f1_iou50"]);recall=float(summaries[scenario]["recall_at_best_macro_f1_iou50"])
            else:
                by_recall={}
                for item in curves:
                    if item["scenario"]==scenario and item["class_name"] in names and item["precision"] not in ("",None):by_recall.setdefault(float(item["recall"]),[]).append(float(item["precision"]))
                candidates=[(2*(sum(v)/len(v))*r/max(sum(v)/len(v)+r,1e-12),sum(v)/len(v),r) for r,v in by_recall.items()];_,precision,recall=max(candidates,default=(0.,0.,0.))
            rows.append({"scenario":scenario,"group":group,"precision_at_best_f1_iou50":precision,"recall_at_best_f1_iou50":recall,"map50":avg("ap50"),"map50_95":avg("ap50_95")})
    return rows
def zero_stats(count):return {"count":count,"mean":0.,"min":0.,"max":0.,"median":0.,"std":0.,"p95":0.,"p99":0.}
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument("--output",type=Path);p.add_argument("--force",action="store_true");a=p.parse_args();root=a.root.resolve();output=(a.output or root/"reports/02_preprocessing").resolve()
    existing = [path for path in output.iterdir() if path.name != ".gitkeep"] if output.exists() else []
    if existing and not a.force:raise FileExistsError(f"Refusing to overwrite {output}; use --force")
    output.mkdir(parents=True,exist_ok=True);paths={"baseline":root/"results/03_resolution/512"};paths.update({m:root/f"results/02_preprocessing/{m}" for m in METHODS[1:]})
    manifests={m:json.loads((path/"benchmark/manifest.json").read_text(encoding="utf-8")) for m,path in paths.items()};group_data={m:groups(path/"metrics") for m,path in paths.items()}
    timing=[];base_manifest=manifests["baseline"]
    for method,manifest in manifests.items():
        for metric in TIMERS:
            current=(zero_stats(manifest["image_count"]) if metric=="enhancement_ms" and method=="baseline" else manifest["summary"].get(metric))
            if metric=="standard_preprocess_ms" and method=="baseline":current=manifest["summary"]["preprocess_ms"]
            base=zero_stats(base_manifest["image_count"]) if metric=="enhancement_ms" else base_manifest["summary"]["preprocess_ms"] if metric=="standard_preprocess_ms" else base_manifest["summary"][metric]
            for stat in STATS:
                value=current.get(stat);reference=base.get(stat);pct=None if reference in (None,0) else (float(value)/float(reference)-1)*100
                timing.append({"method":method,"metric":metric,"statistic":stat,"value":value,"baseline_value":reference,"change_percent":pct})
        for metric in ("fps_from_mean_total","sequential_throughput_fps"):
            value=float(manifest["summary"][metric]);reference=float(base_manifest["summary"][metric]);timing.append({"method":method,"metric":metric,"statistic":"value","value":value,"baseline_value":reference,"change_percent":(value/reference-1)*100})
    quality=[];baseline_groups={(r["scenario"],r["group"]):r for r in group_data["baseline"]}
    for method,rows in group_data.items():
        for item in rows:
            row={"method":method,**item};reference=baseline_groups[(item["scenario"],item["group"])]
            for metric in ("precision_at_best_f1_iou50","recall_at_best_f1_iou50","map50","map50_95"):row[f"{metric}_change_pp"]=(float(item[metric])-float(reference[metric]))*100
            quality.append(row)
    class_rows=[];scenario_rows=[]
    baseline_classes={(r["scenario"],r["class_name"]):r for r in read_csv(paths["baseline"]/"metrics/class_metrics.csv")};baseline_scenarios={r["scenario"]:r for r in read_csv(paths["baseline"]/"metrics/metrics_summary.csv")}
    for method,path in paths.items():
        for item in read_csv(path/"metrics/class_metrics.csv"):
            row={"method":method,**item};reference=baseline_classes[(item["scenario"],item["class_name"])]
            for metric in ("precision_at_best_f1_iou50","recall_at_best_f1_iou50","ap50","ap50_95"):row[f"{metric}_change_pp"]=(float(item[metric])-float(reference[metric]))*100
            class_rows.append(row)
        for item in read_csv(path/"metrics/metrics_summary.csv"):
            row={"method":method,**item};reference=baseline_scenarios[item["scenario"]]
            for metric in ("precision_at_best_macro_f1_iou50","recall_at_best_macro_f1_iou50","map50","map50_95"):row[f"{metric}_change_pp"]=(float(item[metric])-float(reference[metric]))*100
            scenario_rows.append(row)
    resources=[]
    for method,manifest in manifests.items():
        for metric in ("rss_mib","process_cpu_percent","system_cpu_percent"):
            current=manifest["summary"].get(metric,{});base=base_manifest["summary"].get(metric,{})
            for stat in STATS:
                value=current.get(stat);reference=base.get(stat);pct=None if value is None or reference in (None,0) else (float(value)/float(reference)-1)*100
                resources.append({"method":method,"metric":metric,"statistic":stat,"value":value,"baseline_value":reference,"change_percent":pct})
        resources.append({"method":method,"metric":"model_size_bytes","statistic":"value","value":manifest["model_size_bytes"],"baseline_value":base_manifest["model_size_bytes"],"change_percent":(manifest["model_size_bytes"]/base_manifest["model_size_bytes"]-1)*100})
    write_csv(output/"summary_timing.csv",timing);write_csv(output/"summary_quality.csv",quality);write_csv(output/"summary_classes.csv",class_rows);write_csv(output/"summary_scenarios.csv",scenario_rows);write_csv(output/"summary_resources.csv",resources)
    (output/"summary.json").write_text(json.dumps({"baseline":"YOLOv8s 512x512 without enhancement","methods":list(METHODS),"quality_delta_unit":"percentage points","performance_delta_unit":"percent","max_detections":300},ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(output);return 0
if __name__=="__main__":raise SystemExit(main())
