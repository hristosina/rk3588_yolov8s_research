#!/usr/bin/env python3
"""Import compact INT8 artifacts from the preserved RK3588 download."""
from __future__ import annotations
import argparse,shutil
from pathlib import Path

COMPACT=("manifest.json","metrics.json","metrics_summary.csv","class_metrics.csv","group_metrics.csv","pr_curves.csv")
def main():
    p=argparse.ArgumentParser();p.add_argument("--source",required=True,type=Path);p.add_argument("--output",type=Path,default=Path("results/03_quantization"));a=p.parse_args()
    if a.output.exists():raise FileExistsError(f"Refusing to overwrite {a.output}")
    for kind in ("benchmark","metrics"):
        (a.output/"int8"/kind).mkdir(parents=True,exist_ok=True)
    for name in COMPACT:
        for kind in ("benchmark","metrics"):
            source=a.source/"int8"/kind/name
            if source.is_file():shutil.copy2(source,a.output/"int8"/kind/name)
    for name in ("smoke","comparisons"):
        source=a.source/name
        if source.is_dir():shutil.copytree(source,a.output/name)
    if not (a.output/"int8/benchmark/manifest.json").is_file() or not (a.output/"int8/metrics/metrics.json").is_file():raise FileNotFoundError("Incomplete imported result")
    print(a.output);return 0
if __name__=="__main__":raise SystemExit(main())
