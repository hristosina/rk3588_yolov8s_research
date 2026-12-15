#!/usr/bin/env python3
"""Build scene regions from VALIDATION predictions only (never test labels)."""
from __future__ import annotations
import argparse,json,statistics
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument("--predictions",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--split-name",choices=("validation",),required=True);p.add_argument("--rail-confidence",type=float,default=.25);a=p.parse_args();groups={}
    for line in a.predictions.read_text(encoding="utf-8").splitlines():
        if not line:continue
        r=json.loads(line);rails=sorted((d for d in r["detections"] if int(d["class_id"])==1 and float(d["score"])>=a.rail_confidence),key=lambda d:float(d["score"]),reverse=True)
        if rails:
            b=rails[0]["bbox_xyxy"];groups.setdefault(r["scenario"],[]).append([b[0]/r["width"],b[1]/r["height"],b[2]/r["width"],b[3]/r["height"]])
    regions=[]
    for scenario,boxes in sorted(groups.items()):
        regions.append({"scenario":scenario,"image_pattern":"*","boxes_normalized_xyxy":[[statistics.median(x[i] for x in boxes) for i in range(4)]],"source_frames":len(boxes),"source_split":"validation"})
    payload={"description":"Median top-confidence rails box derived from validation predictions","coordinate_format":"normalized_xyxy","regions":regions};a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(a.output);return 0
if __name__=="__main__":raise SystemExit(main())
