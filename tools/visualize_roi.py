#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from pathlib import Path
from PIL import Image,ImageDraw
def load(path):
    return {(r["scenario"],r["image"]):r for r in (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x)}
def main():
    p=argparse.ArgumentParser();p.add_argument("--baseline",type=Path,required=True);p.add_argument("--hard",type=Path,required=True);p.add_argument("--soft",type=Path,required=True);p.add_argument("--hard-decisions",type=Path,required=True);p.add_argument("--dataset",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--limit",type=int,default=10);p.add_argument("--confidence",type=float,default=.25);a=p.parse_args();base=load(a.baseline);hard=load(a.hard);soft=load(a.soft);dec=load(a.hard_decisions);a.output.mkdir(parents=True,exist_ok=False)
    keys=[]
    scenarios=sorted({key[0] for key in base})
    for scenario in scenarios:
        visible=[];changed_candidates=[];fallback=[]
        for key,record in base.items():
            if key[0]!=scenario:continue
            fallback.append(key)
            train_visible=any(int(d["class_id"])==2 and float(d["score"])>=a.confidence for d in record["detections"])
            changed=any((not x["keep"]) or abs(float(x["adjusted_score"])-float(x["original_score"]))>1e-12 for x in dec[key].get("decisions",[]))
            if train_visible:visible.append(key)
            elif changed:changed_candidates.append(key)
        keys.extend((visible or changed_candidates or fallback)[:2])
    keys=keys[:a.limit]
    colors={"baseline":"#ffb000","hard":"#00d060","soft":"#00a0ff"}
    for key in keys:
        image=Image.open(a.dataset/key[0]/"images"/key[1]).convert("RGB");panels=[]
        for mode,records in (("baseline",base),("hard",hard),("soft",soft)):
            panel=image.copy();draw=ImageDraw.Draw(panel);draw.rectangle([0,0,360,42],fill="black");draw.text((10,10),mode.upper(),fill=colors[mode])
            for region in dec[key].get("regions_xyxy",[]):draw.rectangle(region,outline="#d000ff",width=5)
            for d in records[key]["detections"]:
                if int(d["class_id"])==2 and float(d["score"])>=a.confidence:
                    draw.rectangle(d["bbox_xyxy"],outline=colors[mode],width=5);draw.text((d["bbox_xyxy"][0],d["bbox_xyxy"][1]),f"{mode} {float(d['score']):.2f}",fill=colors[mode])
            panels.append(panel)
        canvas=Image.new("RGB",(image.width*3,image.height));
        for i,panel in enumerate(panels):canvas.paste(panel,(i*image.width,0))
        canvas.save(a.output/f"{key[0]}__{key[1]}",quality=90)
    print(a.output);return 0
if __name__=="__main__":raise SystemExit(main())
