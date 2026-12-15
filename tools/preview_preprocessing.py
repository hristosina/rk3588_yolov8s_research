#!/usr/bin/env python3
"""Preview one parameter configuration on a small validation-only image set."""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"core"))
from preprocessing import letterbox_rgb_uint8_with_timing

EXTENSIONS={".jpg",".jpeg",".png",".bmp",".webp",".tif",".tiff"}
def title(image,text):
    result=image.copy();cv2.rectangle(result,(0,0),(result.shape[1],28),(0,0,0),cv2.FILLED);cv2.putText(result,text,(7,20),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA);return result
def main():
    p=argparse.ArgumentParser();p.add_argument("--config",required=True,type=Path);p.add_argument("--images",required=True,type=Path);p.add_argument("--output",required=True,type=Path);p.add_argument("--limit",type=int,default=10);a=p.parse_args()
    if a.output.exists():raise FileExistsError(f"Refusing to overwrite {a.output}")
    config=json.loads(a.config.read_text(encoding="utf-8"));method=config["models"][0].get("enhancement",{"method":"baseline"});size=int(config["input_size"]);a.output.mkdir(parents=True)
    paths=sorted(x for x in a.images.iterdir() if x.is_file() and x.suffix.lower() in EXTENSIONS)[:a.limit];rows=[]
    if not paths:raise ValueError(f"No images in {a.images}")
    for path in paths:
        image=cv2.imread(str(path));
        if image is None:raise ValueError(f"Cannot decode {path}")
        _array,_transform,timings,processed=letterbox_rgb_uint8_with_timing(image,size,enhancement=method,return_resized=True)
        baseline=cv2.resize(image,(processed.shape[1],processed.shape[0]),interpolation=cv2.INTER_LINEAR)
        panel=cv2.hconcat((title(baseline,"resized baseline"),title(processed,method["method"])))
        cv2.imwrite(str(a.output/f"{path.stem}.jpg"),panel);rows.append({"image":path.name,**timings})
    with (a.output/"timings.csv").open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (a.output/"parameters.json").write_text(json.dumps({"config":str(a.config.resolve()),"input_size":size,"enhancement":method},ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(a.output);return 0
if __name__=="__main__":raise SystemExit(main())
