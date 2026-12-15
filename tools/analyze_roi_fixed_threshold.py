#!/usr/bin/env python3
"""Count train TP/FP/FN and correctly matched detections suppressed by ROI."""
from __future__ import annotations
import argparse,json
from pathlib import Path

def iou(a,b):
    x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1); aa=max(0,a[2]-a[0])*max(0,a[3]-a[1]);bb=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/max(aa+bb-inter,1e-12)
def ground_truth(dataset,record):
    path=dataset/record["scenario"]/"labels"/Path(record["image"]).with_suffix(".txt"); out=[]
    if not path.is_file():return out
    w,h=record["width"],record["height"]
    for line in path.read_text(encoding="utf-8").splitlines():
        f=line.split()
        if f and int(f[0])==2:
            cx,cy,bw,bh=map(float,f[1:]);out.append([(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h])
    return out
def match(candidates,gt,threshold):
    used=set();matched=set();tp=fp=0
    for index,box,score in sorted(candidates,key=lambda x:x[2],reverse=True):
        best=max(((iou(box,g),j) for j,g in enumerate(gt) if j not in used),default=(0,-1))
        if best[0]>=threshold:tp+=1;used.add(best[1]);matched.add(index)
        else:fp+=1
    return tp,fp,len(gt)-len(used),matched
def main():
    p=argparse.ArgumentParser();p.add_argument("--baseline",type=Path,required=True);p.add_argument("--decisions",type=Path,required=True);p.add_argument("--dataset",type=Path,required=True);p.add_argument("--mode",choices=("hard","soft"),required=True);p.add_argument("--confidence",type=float,default=.25);p.add_argument("--iou",type=float,default=.5);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    decision_map={}
    for line in a.decisions.read_text(encoding="utf-8").splitlines():
        d=json.loads(line);decision_map[(d["scenario"],d["image"])]=d["decisions"]
    totals={"baseline_tp":0,"baseline_fp":0,"baseline_fn":0,"variant_tp":0,"variant_fp":0,"variant_fn":0,"correct_baseline_detections_suppressed":0,"images":0}
    scenarios={}
    for line in a.baseline.read_text(encoding="utf-8").splitlines():
        if not line:continue
        r=json.loads(line);key=(r["scenario"],r["image"]);gt=ground_truth(a.dataset,r)
        base=[(i,d["bbox_xyxy"],float(d["score"])) for i,d in enumerate(r["detections"]) if int(d["class_id"])==2 and float(d["score"])>=a.confidence]
        decisions={int(d["detection_index"]):d for d in decision_map[key]}
        variant=[]
        for i,d in decisions.items():
            score=float(d["adjusted_score"]);active=bool(d["keep"]) and score>=a.confidence
            if active:variant.append((i,d["bbox_xyxy"],score))
        btp,bfp,bfn,bmatched=match(base,gt,a.iou);vtp,vfp,vfn,_=match(variant,gt,a.iou)
        active_ids={x[0] for x in variant};suppressed=len(bmatched-active_ids)
        row=scenarios.setdefault(r["scenario"],{k:0 for k in totals if k!="images"});row["images"]=row.get("images",0)+1
        for target,value in (("baseline_tp",btp),("baseline_fp",bfp),("baseline_fn",bfn),("variant_tp",vtp),("variant_fp",vfp),("variant_fn",vfn),("correct_baseline_detections_suppressed",suppressed)):
            totals[target]+=value;row[target]+=value
        totals["images"]+=1
    for row in [totals,*scenarios.values()]:
        row["variant_precision"]=row["variant_tp"]/max(row["variant_tp"]+row["variant_fp"],1);row["variant_recall"]=row["variant_tp"]/max(row["variant_tp"]+row["variant_fn"],1)
        row["baseline_precision"]=row["baseline_tp"]/max(row["baseline_tp"]+row["baseline_fp"],1);row["baseline_recall"]=row["baseline_tp"]/max(row["baseline_tp"]+row["baseline_fn"],1)
    result={"mode":a.mode,"confidence":a.confidence,"matching_iou":a.iou,"combined":totals,"scenarios":[{"scenario":k,**v} for k,v in sorted(scenarios.items())]}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(json.dumps(result,ensure_ascii=False,indent=2));return 0
if __name__=="__main__":raise SystemExit(main())
