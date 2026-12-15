#!/usr/bin/env python3
"""Build 05_QUANTIZATION_THESIS_DATA.zip without models or raw predictions."""
from __future__ import annotations
import argparse,hashlib,json,zipfile
from pathlib import Path

COMPACT={"manifest.json","metrics.json","metrics_summary.csv","class_metrics.csv","group_metrics.csv","pr_curves.csv","tensor_comparison.json"}
FORBIDDEN={".rknn",".onnx",".pt",".pth",".npy",".npz",".bin"}
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument("--output",type=Path);p.add_argument("--force",action="store_true");a=p.parse_args();root=a.root.resolve();output=(a.output or root/"05_QUANTIZATION_THESIS_DATA.zip").resolve()
    if output.exists() and not a.force:raise FileExistsError(f"Refusing to overwrite {output}; use --force")
    files=[]
    for name in ("README.md","RESEARCH_LOG.md","SOURCES.md","AGENTS.md","requirements.txt"):
        if (root/name).is_file():files.append(root/name)
    for folder in ("core","scripts","tools","docs","experiments/03_quantization","reports/03_quantization"):
        path=root/folder
        if path.is_dir():files += [x for x in path.rglob("*") if x.is_file() and "__pycache__" not in x.parts]
    files += list((root/"configs").glob("quantization_*.json"))
    for relative in ("results/03_resolution/512","results/03_quantization/int8","results/03_quantization/smoke"):
        path=root/relative
        if path.is_dir():files += [x for x in path.rglob("*") if x.is_file() and x.name in COMPACT]
    comparisons=root/"results/03_quantization/comparisons"
    if comparisons.is_dir():files += [x for x in comparisons.rglob("*") if x.is_file() and x.suffix.lower() in {".jpg",".json"}]
    calibration=root/"experiments/03_quantization/calibration"
    if calibration.is_dir():files += [x for x in calibration.rglob("*") if x.is_file() and x.suffix.lower() in {".json",".csv",".txt"}]
    files=sorted(set(x for x in files if x.suffix.lower() not in FORBIDDEN|{".log"} and x.name!="predictions.jsonl"))
    manifest=[]
    with zipfile.ZipFile(output,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for path in files:
            name=path.relative_to(root).as_posix();data=path.read_bytes();archive.writestr(name,data);manifest.append({"path":name,"size":len(data),"sha256":hashlib.sha256(data).hexdigest()})
        archive.writestr("ARCHIVE_MANIFEST.json",json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    print(f"Created {output} ({output.stat().st_size} bytes, {len(files)} source files)");return 0
if __name__=="__main__":raise SystemExit(main())
