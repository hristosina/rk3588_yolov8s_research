#!/usr/bin/env python3
"""Import compact ROI artifacts from a preserved board download."""
from __future__ import annotations
import argparse,shutil
from pathlib import Path
SKIP={"predictions.jsonl","decisions.jsonl"}
def copy_compact(source:Path,target:Path):
    for path in source.rglob("*"):
        if not path.is_file() or path.name in SKIP:continue
        relative=path.relative_to(source);destination=target/relative;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,destination)
def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]);a=p.parse_args();root=a.root.resolve();results=root/"results/04_roi";reports=root/"reports/04_roi"
    if results.exists() or reports.exists():raise FileExistsError("Refusing to overwrite results/04_roi or reports/04_roi")
    copy_compact(a.source/"results/04_roi",results);copy_compact(a.source/"reports/04_roi",reports)
    if not (results/"hard/metrics/metrics.json").is_file() or not (results/"soft/metrics/metrics.json").is_file():raise FileNotFoundError("Incomplete ROI download")
    print(f"Imported compact results to {results}");return 0
if __name__=="__main__":raise SystemExit(main())
