#!/usr/bin/env python3
"""Create 2x2 original/gamma/CLAHE/DCP panels for fixed control images."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"core"))
from preprocessing import letterbox_rgb_uint8_with_timing

METHODS=("baseline","gamma","clahe","dcp")
def labelled(image,text):
    out=image.copy();cv2.rectangle(out,(0,0),(out.shape[1],28),(0,0,0),cv2.FILLED);cv2.putText(out,text,(7,20),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA);return out
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument("--controls",required=True,type=Path);p.add_argument("--output",required=True,type=Path);a=p.parse_args()
    if a.output.exists():raise FileExistsError(f"Refusing to overwrite {a.output}")
    a.output.mkdir(parents=True);configs={m:json.loads((a.root/f"configs/preprocessing_{m}.json").read_text(encoding="utf-8")) for m in METHODS}
    manifest=json.loads((a.controls/"manifest.json").read_text(encoding="utf-8"));records=[]
    for record in manifest["records"]:
        path=a.controls/"images"/record["image"];image=cv2.imread(str(path));tiles=[];timings={}
        for method in METHODS:
            model=configs[method]["models"][0];_array,_transform,measured,processed=letterbox_rgb_uint8_with_timing(image,512,enhancement=model["enhancement"],return_resized=True)
            tiles.append(labelled(processed,model["display_name"]));timings[method]=measured
        panel=cv2.vconcat((cv2.hconcat(tiles[:2]),cv2.hconcat(tiles[2:])));output=a.output/f"{path.stem}.jpg";cv2.imwrite(str(output),panel);records.append({"image":record["image"],"scenario":record["scenario"],"output":output.name,"timings_ms":timings})
    (a.output/"manifest.json").write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(a.output);return 0
if __name__=="__main__":raise SystemExit(main())
