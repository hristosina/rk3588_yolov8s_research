#!/usr/bin/env python3
"""Compare completed YOLOv8s 512 FP16 and INT8 experiments."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path

STATS=("count","mean","min","max","median","std","p95","p99")
TIMERS=("preprocess_ms","inference_ms","postprocess_performance_ms","postprocess_quality_ms","total_performance_ms")

def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:return list(csv.DictReader(stream))
def write_csv(path,rows):
    if not rows:return
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument("--output",type=Path);p.add_argument("--force",action="store_true");a=p.parse_args()
    root=a.root.resolve();output=(a.output or root/"reports/03_quantization").resolve()
    existing=[x for x in output.iterdir() if x.name!=".gitkeep"] if output.exists() else []
    if existing and not a.force:raise FileExistsError(f"Refusing to overwrite {output}; use --force")
    output.mkdir(parents=True,exist_ok=True)
    paths={"fp16":root/"results/03_resolution/512","int8":root/"results/03_quantization/int8"}
    manifests={key:json.loads((path/"benchmark/manifest.json").read_text(encoding="utf-8")) for key,path in paths.items()}
    if manifests["fp16"]["parameters"]["max_detections"]!=300 or manifests["int8"]["parameters"]["max_detections"]!=300:raise ValueError("maxDets must equal 300")
    if manifests["fp16"]["image_count"]!=manifests["int8"]["image_count"]:raise ValueError("Image counts differ")
    timing=[];base=manifests["fp16"]
    for precision,manifest in manifests.items():
        for metric in TIMERS:
            for statistic in STATS:
                value=manifest["summary"][metric].get(statistic);reference=base["summary"][metric].get(statistic)
                change=None if reference in (None,0) else (float(value)/float(reference)-1)*100
                timing.append({"precision":precision,"metric":metric,"statistic":statistic,"value":value,"fp16_value":reference,"change_percent":change})
        for metric in ("fps_from_mean_total","sequential_throughput_fps"):
            value=float(manifest["summary"][metric]);reference=float(base["summary"][metric])
            timing.append({"precision":precision,"metric":metric,"statistic":"value","value":value,"fp16_value":reference,"change_percent":(value/reference-1)*100})
    scenarios=[];base_s={r["scenario"]:r for r in read_csv(paths["fp16"]/"metrics/metrics_summary.csv")}
    for precision,path in paths.items():
        for item in read_csv(path/"metrics/metrics_summary.csv"):
            row={"precision":precision,**item};reference=base_s[item["scenario"]]
            for metric in ("precision_at_best_macro_f1_iou50","recall_at_best_macro_f1_iou50","map50","map50_95"):
                row[f"{metric}_change_pp"]=(float(item[metric])-float(reference[metric]))*100
            scenarios.append(row)
    classes=[];base_c={(r["scenario"],r["class_name"]):r for r in read_csv(paths["fp16"]/"metrics/class_metrics.csv")}
    for precision,path in paths.items():
        for item in read_csv(path/"metrics/class_metrics.csv"):
            row={"precision":precision,**item};reference=base_c[(item["scenario"],item["class_name"])]
            for metric in ("precision_at_best_f1_iou50","recall_at_best_f1_iou50","ap50","ap50_95"):
                row[f"{metric}_change_pp"]=(float(item[metric])-float(reference[metric]))*100
            classes.append(row)
    groups=[];base_g={(r["scenario"],r["group"]):r for r in read_csv(paths["fp16"]/"metrics/group_metrics.csv")}
    for precision,path in paths.items():
        for item in read_csv(path/"metrics/group_metrics.csv"):
            row={"precision":precision,**item};reference=base_g[(item["scenario"],item["group"])]
            for metric in ("precision_at_best_f1_iou50","recall_at_best_f1_iou50","map50","map50_95"):
                row[f"{metric}_change_pp"]=(float(item[metric])-float(reference[metric]))*100
            groups.append(row)
    resources=[]
    for precision,manifest in manifests.items():
        for metric in ("rss_mib","process_cpu_percent","system_cpu_percent"):
            current=manifest["summary"].get(metric,{});reference=base["summary"].get(metric,{})
            for statistic in STATS:
                value=current.get(statistic);base_value=reference.get(statistic);change=None if value is None or base_value in (None,0) else (float(value)/float(base_value)-1)*100
                resources.append({"precision":precision,"metric":metric,"statistic":statistic,"value":value,"fp16_value":base_value,"change_percent":change})
        size=manifest["model_size_bytes"];base_size=base["model_size_bytes"]
        resources.append({"precision":precision,"metric":"model_size_bytes","statistic":"value","value":size,"fp16_value":base_size,"change_percent":(size/base_size-1)*100})
    write_csv(output/"summary_timing.csv",timing);write_csv(output/"summary_scenarios.csv",scenarios);write_csv(output/"summary_classes.csv",classes);write_csv(output/"summary_groups.csv",groups);write_csv(output/"summary_resources.csv",resources)
    (output/"summary.json").write_text(json.dumps({"baseline":"YOLOv8s 512x512 FP16","candidate":"YOLOv8s 512x512 INT8 PTQ","quality_delta_unit":"percentage points","performance_delta_unit":"percent","max_detections":300},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(output);return 0
if __name__=="__main__":raise SystemExit(main())
