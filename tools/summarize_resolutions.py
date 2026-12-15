#!/usr/bin/env python3
"""Build editable CSV/JSON comparisons and deltas relative to 768x768."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path

RESOLUTIONS=(768,640,512); STATS=("count","mean","min","max","median","std","p95","p99")
TIMERS=("preprocess_ms","inference_ms","postprocess_performance_ms","total_performance_ms","rss_mib")
def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def write_csv(path,rows):
    if not rows:return
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def delta(value,base):
    return (value-base, None if base==0 else (value/base-1)*100)
def groups(metrics_dir):
    path=metrics_dir/"group_metrics.csv"
    if path.is_file():return read_csv(path)
    rows=[]; classes=read_csv(metrics_dir/"class_metrics.csv"); curves=read_csv(metrics_dir/"pr_curves.csv"); summaries={r["scenario"]:r for r in read_csv(metrics_dir/"metrics_summary.csv")}
    for scenario in sorted({r["scenario"] for r in classes}):
        source=[r for r in classes if r["scenario"]==scenario]
        for group,names in (("all_classes",{"person","rails","train","vehicle"}),("moving_objects_no_rails",{"person","train","vehicle"})):
            s=[r for r in source if r["class_name"] in names]
            avg=lambda k:sum(float(r[k]) for r in s)/len(s)
            if group=="all_classes": p=float(summaries[scenario]["precision_at_best_macro_f1_iou50"]);r=float(summaries[scenario]["recall_at_best_macro_f1_iou50"])
            else:
                by_recall={}
                for item in curves:
                    if item["scenario"]==scenario and item["class_name"] in names and item["precision"] not in ("",None):by_recall.setdefault(float(item["recall"]),[]).append(float(item["precision"]))
                candidates=[(2*sum(v)/len(v)*rec/max(sum(v)/len(v)+rec,1e-12),sum(v)/len(v),rec) for rec,v in by_recall.items()]
                _,p,r=max(candidates,default=(0.0,0.0,0.0))
            rows.append({"scenario":scenario,"group":group,"precision_at_best_f1_iou50":p,"recall_at_best_f1_iou50":r,"map50":avg("ap50"),"map50_95":avg("ap50_95")})
    return rows
def main():
    p=argparse.ArgumentParser();p.add_argument("--results-root",type=Path,default=Path("results/03_resolution"));p.add_argument("--output",type=Path,default=Path("reports/03_resolution"));p.add_argument("--force",action="store_true");a=p.parse_args()
    if a.output.exists() and any(a.output.iterdir()) and not a.force:raise FileExistsError(f"Refusing to overwrite {a.output}; use --force")
    a.output.mkdir(parents=True,exist_ok=True); manifests={}; group_data={}; class_rows=[]; scenario_rows=[]
    for res in RESOLUTIONS:
        base=a.results_root/str(res); manifests[res]=json.loads((base/"benchmark/manifest.json").read_text(encoding="utf-8")); group_data[res]=groups(base/"metrics")
        class_rows += [{"resolution":res,**r} for r in read_csv(base/"metrics/class_metrics.csv")]
        scenario_rows += [{"resolution":res,**r} for r in read_csv(base/"metrics/metrics_summary.csv")]
    timing=[]
    for res,m in manifests.items():
        for metric in TIMERS:
            for stat in STATS:
                value=m["summary"][metric].get(stat)
                b=manifests[768]["summary"][metric].get(stat); d,pct=delta(float(value),float(b)) if value is not None and b is not None else (None,None)
                timing.append({"resolution":res,"metric":metric,"statistic":stat,"value":value,"delta_vs_768":d,"delta_percent_vs_768":pct})
        for metric in ("fps_from_mean_total","sequential_throughput_fps"):
            value=float(m["summary"][metric]);b=float(manifests[768]["summary"][metric]);d,pct=delta(value,b)
            timing.append({"resolution":res,"metric":metric,"statistic":"value","value":value,"delta_vs_768":d,"delta_percent_vs_768":pct})
        timing.append({"resolution":res,"metric":"model_size_bytes","statistic":"value","value":m["model_size_bytes"],"delta_vs_768":int(m["model_size_bytes"])-int(manifests[768]["model_size_bytes"]),"delta_percent_vs_768":(int(m["model_size_bytes"])/int(manifests[768]["model_size_bytes"])-1)*100})
    quality=[]
    baseline={(r["scenario"],r["group"]):r for r in group_data[768]}
    for res,rows in group_data.items():
        for r in rows:
            row={"resolution":res,**r};b=baseline[(r["scenario"],r["group"])]
            for metric in ("precision_at_best_f1_iou50","recall_at_best_f1_iou50","map50","map50_95"):
                d,pct=delta(float(r[metric]),float(b[metric]));row[f"{metric}_delta_vs_768"]=d;row[f"{metric}_delta_percent_vs_768"]=pct
            quality.append(row)
    write_csv(a.output/"summary_timing.csv",timing);write_csv(a.output/"summary_quality.csv",quality);write_csv(a.output/"summary_classes.csv",class_rows);write_csv(a.output/"summary_scenarios.csv",scenario_rows)
    payload={"baseline_resolution":768,"resolutions":list(RESOLUTIONS),"max_detections":300,"files":["summary_timing.csv","summary_quality.csv","summary_classes.csv","summary_scenarios.csv"]}
    (a.output/"summary.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(a.output);return 0
if __name__=="__main__":raise SystemExit(main())
