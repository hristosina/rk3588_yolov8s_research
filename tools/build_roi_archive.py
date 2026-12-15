#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,zipfile
from pathlib import Path
FORBIDDEN={".rknn",".onnx",".pt",".pth",".npy",".npz",".bin"};COMPACT={"metrics.json","metrics_summary.csv","class_metrics.csv","group_metrics.csv","pr_curves.csv","roi_summary.json","fixed_threshold.json"}
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument("--output",type=Path);p.add_argument("--force",action="store_true");a=p.parse_args();root=a.root.resolve();out=(a.output or root/"06_ROI_THESIS_DATA.zip").resolve()
    if out.exists() and not a.force:raise FileExistsError(f"Refusing to overwrite {out}")
    files=[]
    for name in ("README.md","RESEARCH_LOG.md","SOURCES.md","AGENTS.md","requirements.txt"):
        if (root/name).is_file():files.append(root/name)
    for folder in ("core","scripts","tools","docs","experiments/04_roi","reports/04_roi"):
        d=root/folder
        if d.is_dir():files += [x for x in d.rglob("*") if x.is_file() and "__pycache__" not in x.parts]
    files += list((root/"configs").glob("roi_*.json"))
    result=root/"results/04_roi"
    if result.is_dir():files += [x for x in result.rglob("*") if x.is_file() and (x.name in COMPACT or ("comparisons" in x.parts and x.suffix.lower() in {".jpg",".json"}))]
    files=sorted(set(x for x in files if x.suffix.lower() not in FORBIDDEN|{".log"} and x.name not in {"predictions.jsonl","decisions.jsonl"}))
    manifest=[]
    with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for path in files:
            data=path.read_bytes();name=path.relative_to(root).as_posix();z.writestr(name,data);manifest.append({"path":name,"size":len(data),"sha256":hashlib.sha256(data).hexdigest()})
        z.writestr("ARCHIVE_MANIFEST.json",json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    print(f"Created {out} ({out.stat().st_size} bytes, {len(files)} source files)");return 0
if __name__=="__main__":raise SystemExit(main())
