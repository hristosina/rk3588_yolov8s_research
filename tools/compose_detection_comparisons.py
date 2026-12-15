#!/usr/bin/env python3
"""Compose four smoke visualizations of the same frames into 2x2 panels."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import cv2

METHODS=("baseline","gamma","clahe","dcp")
def main():
    p=argparse.ArgumentParser();p.add_argument("--smoke-root",required=True,type=Path);p.add_argument("--controls",required=True,type=Path);p.add_argument("--output",required=True,type=Path);a=p.parse_args()
    if a.output.exists():raise FileExistsError(f"Refusing to overwrite {a.output}")
    a.output.mkdir(parents=True);manifest=json.loads((a.controls/"manifest.json").read_text(encoding="utf-8"));written=[]
    for record in manifest["records"]:
        name=f"{Path(record['image']).stem}.jpg";tiles=[]
        for method in METHODS:
            path=a.smoke_root/method/"yolov8s"/name
            image=cv2.imread(str(path));
            if image is None:raise FileNotFoundError(path)
            tiles.append(cv2.resize(image,(image.shape[1]//2,image.shape[0]//2),interpolation=cv2.INTER_AREA))
        output=a.output/name;cv2.imwrite(str(output),cv2.vconcat((cv2.hconcat(tiles[:2]),cv2.hconcat(tiles[2:]))));written.append({"scenario":record["scenario"],"image":record["image"],"output":name})
    (a.output/"manifest.json").write_text(json.dumps(written,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(a.output);return 0
if __name__=="__main__":raise SystemExit(main())
