#!/usr/bin/env python3
"""Create FP16/INT8 side-by-side smoke visualizations."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import cv2

def main():
    p=argparse.ArgumentParser();p.add_argument("--smoke",required=True,type=Path);p.add_argument("--controls",required=True,type=Path);p.add_argument("--output",required=True,type=Path);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True);controls=json.loads(a.controls.read_text(encoding="utf-8"));written=[]
    for record in controls["records"]:
        name=f"{Path(record['image']).stem}.jpg";tiles=[]
        for model in ("fp16","int8"):
            path=a.smoke/model/name;image=cv2.imread(str(path))
            if image is None:raise FileNotFoundError(path)
            tiles.append(image)
        height=min(item.shape[0] for item in tiles);tiles=[cv2.resize(item,(round(item.shape[1]*height/item.shape[0]),height),interpolation=cv2.INTER_AREA) for item in tiles]
        output=a.output/name
        if not cv2.imwrite(str(output),cv2.hconcat(tiles)):raise RuntimeError(output)
        written.append({"scenario":record["scenario"],"image":record["image"],"output":name})
    (a.output/"manifest.json").write_text(json.dumps(written,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(a.output);return 0
if __name__=="__main__":raise SystemExit(main())
