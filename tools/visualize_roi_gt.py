#!/usr/bin/env python3
"""Create five-panel dynamic-versus-GT ROI diagnostic comparisons."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from PIL import Image,ImageDraw

def load(path):
    with path.open(encoding="utf-8") as stream:
        return {(r["scenario"],r["image"]):r for r in (json.loads(x) for x in stream if x.strip())}

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument("--dataset",type=Path,required=True);p.add_argument("--output",type=Path);p.add_argument("--limit",type=int,default=15);p.add_argument("--confidence",type=float,default=.25);a=p.parse_args();root=a.root.resolve();out=(a.output or root/"results/04_roi_gt/comparisons").resolve();out.mkdir(parents=True,exist_ok=False)
    modes={"baseline":root/"results/04_roi/baseline/predictions.jsonl","dynamic_hard":root/"results/04_roi/hard/predictions.jsonl","dynamic_soft":root/"results/04_roi/soft/predictions.jsonl","gt_hard":root/"results/04_roi_gt/gt_hard/predictions.jsonl","gt_soft":root/"results/04_roi_gt/gt_soft/predictions.jsonl"}
    records={name:load(path) for name,path in modes.items()};dynamic=load(root/"results/04_roi/hard/decisions.jsonl");gt=load(root/"results/04_roi_gt/gt_hard/decisions.jsonl")
    candidates=[]
    for key,base in records["baseline"].items():
        visible=sum(int(d["class_id"])==2 and float(d["score"])>=a.confidence for d in base["detections"])
        dynamic_missing=not dynamic[key].get("regions_xyxy") and bool(gt[key].get("regions_xyxy"))
        different=len(records["dynamic_hard"][key]["detections"])!=len(records["gt_hard"][key]["detections"])
        if visible or different:candidates.append((int(dynamic_missing)*10+int(different)*5+visible,key))
    selected=[];per_scenario={}
    for _,key in sorted(candidates,key=lambda x:(-x[0],x[1])):
        if per_scenario.get(key[0],0)>=3:continue
        selected.append(key);per_scenario[key[0]]=per_scenario.get(key[0],0)+1
        if len(selected)>=a.limit:break
    colors={"baseline":"#ffb000","dynamic_hard":"#00d060","dynamic_soft":"#00a0ff","gt_hard":"#40e0d0","gt_soft":"#ff60c0"}
    index=[]
    for key in selected:
        image=Image.open(a.dataset/key[0]/"images"/key[1]).convert("RGB");panels=[]
        for mode in modes:
            panel=image.copy();draw=ImageDraw.Draw(panel);draw.rectangle([0,0,500,42],fill="black");draw.text((10,10),mode.upper(),fill=colors[mode])
            regions=[] if mode=="baseline" else (dynamic[key]["regions_xyxy"] if mode.startswith("dynamic") else gt[key]["regions_xyxy"])
            for region in regions:draw.rectangle(region,outline="#d000ff" if mode.startswith("dynamic") else "#00ffff",width=5)
            for d in records[mode][key]["detections"]:
                if int(d["class_id"])==2 and float(d["score"])>=a.confidence:
                    draw.rectangle(d["bbox_xyxy"],outline=colors[mode],width=5);draw.text((d["bbox_xyxy"][0],d["bbox_xyxy"][1]),f"{float(d['score']):.2f}",fill=colors[mode])
            panels.append(panel)
        canvas=Image.new("RGB",(image.width*5,image.height))
        for i,panel in enumerate(panels):canvas.paste(panel,(i*image.width,0))
        target=out/f"{key[0]}__{key[1]}";canvas.save(target,quality=88)
        index.append({"scenario":key[0],"image":key[1],"dynamic_roi_available":bool(dynamic[key]["regions_xyxy"]),"gt_roi_available":bool(gt[key]["regions_xyxy"]),"file":target.name})
    (out/"index.json").write_text(json.dumps(index,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(out);return 0
if __name__=="__main__":raise SystemExit(main())
