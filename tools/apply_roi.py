#!/usr/bin/env python3
"""Apply baseline/hard/soft train ROI to saved JSONL predictions."""
from __future__ import annotations
import argparse, json, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from roi import apply_record

def load_gt_rails(dataset: Path, record: dict, rail_class_id: int) -> list[list[float]]:
    """Read normalized YOLO GT rails and return pixel xyxy boxes for one image."""
    label = dataset / record["scenario"] / "labels" / Path(record["image"]).with_suffix(".txt")
    boxes = []
    if not label.is_file():
        return boxes
    width, height = float(record["width"]), float(record["height"])
    for line_number, raw in enumerate(label.read_text(encoding="utf-8").splitlines(), start=1):
        fields = raw.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f"{label}:{line_number}: expected 5 YOLO fields")
        if int(fields[0]) != rail_class_id:
            continue
        cx, cy, bw, bh = map(float, fields[1:])
        boxes.append([(cx-bw/2)*width, (cy-bh/2)*height,
                      (cx+bw/2)*width, (cy+bh/2)*height])
    return boxes

def stats(values):
    ordered=sorted(values)
    def q(p):
        if not ordered:return 0.0
        x=(len(ordered)-1)*p; lo=int(x); hi=min(lo+1,len(ordered)-1); return ordered[lo]+(ordered[hi]-ordered[lo])*(x-lo)
    return {"count":len(values),"mean":statistics.fmean(values) if values else 0.0,"min":min(values,default=0.0),
            "max":max(values,default=0.0),"median":statistics.median(values) if values else 0.0,
            "std":statistics.pstdev(values) if len(values)>1 else 0.0,"p95":q(.95),"p99":q(.99)}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--input",type=Path,required=True); p.add_argument("--config",type=Path,required=True)
    p.add_argument("--mode",choices=("baseline","hard","soft"),required=True); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--static-rois",type=Path); p.add_argument("--dataset",type=Path)
    p.add_argument("--limit",type=int); p.add_argument("--force",action="store_true"); a=p.parse_args()
    if a.output.exists() and not a.force: raise FileExistsError(f"Refusing to overwrite {a.output}")
    a.output.mkdir(parents=True,exist_ok=True); cfg=json.loads(a.config.read_text(encoding="utf-8"))
    if cfg.get("rail_source") == "ground_truth" and a.dataset is None:
        raise ValueError("--dataset is required when rail_source=ground_truth")
    static_path=a.static_rois or (a.config.parent.parent/cfg["static_rois"] if cfg.get("static_rois") else None)
    static=json.loads(static_path.read_text(encoding="utf-8")) if static_path and static_path.is_file() else None
    times=[]; fallback=0; images=0; trains=0; excluded=0; rescored=0
    with a.input.open(encoding="utf-8") as source, (a.output/"predictions.jsonl").open("w",encoding="utf-8") as target, (a.output/"decisions.jsonl").open("w",encoding="utf-8") as decision_file:
        for raw in source:
            if not raw.strip():continue
            if a.limit is not None and images>=a.limit:break
            record=json.loads(raw)
            start=time.perf_counter_ns()
            if cfg.get("rail_source") == "ground_truth":
                record["gt_rails_xyxy"] = load_gt_rails(a.dataset, record, int(cfg["rail_class_id"]))
            changed,decisions,regions=apply_record(record,cfg,a.mode,static); elapsed=(time.perf_counter_ns()-start)/1e6
            changed.pop("gt_rails_xyxy", None)
            times.append(elapsed); images+=1; fallback+=int(not regions); trains+=len(decisions); excluded+=sum(not x["keep"] for x in decisions); rescored+=sum(x["action"]=="rescore" for x in decisions)
            target.write(json.dumps(changed,ensure_ascii=False,separators=(",",":"))+"\n")
            decision_file.write(json.dumps({"scenario":record["scenario"],"image":record["image"],"regions_xyxy":regions,"decisions":decisions},ensure_ascii=False,separators=(",",":"))+"\n")
            if images%500==0:print(f"{a.mode}: {images} images",flush=True)
    summary={"mode":a.mode,"images":images,"train_candidates":trains,"excluded":excluded,"rescored":rescored,
             "images_without_reliable_rails":fallback,"missing_rails_fraction":fallback/images if images else 0.0,
             "rail_source":cfg.get("rail_source"),
             "roi_time_ms":stats(times),"config":cfg}
    (a.output/"roi_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2)); return 0
if __name__=="__main__":raise SystemExit(main())
