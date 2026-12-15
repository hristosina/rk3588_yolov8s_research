#!/usr/bin/env python3
"""Create a deterministic, small, flat control set from every scenario."""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path

EXTENSIONS={".jpg",".jpeg",".png",".bmp",".webp",".tif",".tiff"}
def main() -> int:
    p=argparse.ArgumentParser();p.add_argument("--dataset",required=True,type=Path);p.add_argument("--output",required=True,type=Path);p.add_argument("--per-scenario",type=int,default=1);a=p.parse_args()
    if a.per_scenario<=0:raise ValueError("--per-scenario must be positive")
    if a.output.exists():raise FileExistsError(f"Refusing to overwrite {a.output}")
    images_out=a.output/"images";labels_out=a.output/"labels";images_out.mkdir(parents=True);labels_out.mkdir()
    records=[]
    for scenario in sorted(path for path in a.dataset.iterdir() if path.is_dir()):
        images=sorted(path for path in (scenario/"images").iterdir() if path.is_file() and path.suffix.lower() in EXTENSIONS)
        if not images:raise ValueError(f"No images in scenario {scenario.name}")
        if len(images)<a.per_scenario:raise ValueError(f"Not enough images in {scenario.name}")
        # Equidistant deterministic samples; parameters must be chosen on a separate validation set.
        indices=[round(i*(len(images)-1)/max(1,a.per_scenario-1)) for i in range(a.per_scenario)] if a.per_scenario>1 else [len(images)//2]
        for index in indices:
            source=images[index];name=f"{scenario.name}__{source.name}";target=images_out/name;shutil.copy2(source,target)
            label_source=scenario/"labels"/f"{source.stem}.txt";label_target=labels_out/f"{Path(name).stem}.txt"
            if label_source.is_file():shutil.copy2(label_source,label_target)
            else:label_target.write_text("",encoding="utf-8")
            records.append({"scenario":scenario.name,"source_image":str(source.resolve()),"image":name,"label":label_target.name,"selection_index":index})
    payload={"dataset":str(a.dataset.resolve()),"per_scenario":a.per_scenario,"count":len(records),"selection":"middle image for n=1; equidistant deterministic indices otherwise","records":records}
    (a.output/"manifest.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(json.dumps(payload,ensure_ascii=False,indent=2));return 0
if __name__=="__main__":raise SystemExit(main())
