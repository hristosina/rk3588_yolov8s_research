#!/usr/bin/env python3
"""Copy the completed 768x768 compact artifacts into this experiment tree."""
from __future__ import annotations
import argparse, shutil
from pathlib import Path

def main() -> int:
    p=argparse.ArgumentParser(); p.add_argument("--benchmark-dir",required=True,type=Path); p.add_argument("--metrics-dir",required=True,type=Path); p.add_argument("--output",type=Path,default=Path("results/03_resolution/768")); a=p.parse_args()
    if a.output.exists(): raise FileExistsError(f"Refusing to overwrite {a.output}")
    (a.output/"benchmark").mkdir(parents=True); (a.output/"metrics").mkdir()
    for name in ("manifest.json","timings.csv","resource_samples.csv"):
        source=a.benchmark_dir/name
        if source.is_file(): shutil.copy2(source,a.output/"benchmark"/name)
    for name in ("metrics.json","metrics_summary.csv","class_metrics.csv","pr_curves.csv","group_metrics.csv"):
        source=a.metrics_dir/name
        if source.is_file(): shutil.copy2(source,a.output/"metrics"/name)
    print(f"Imported baseline to {a.output}"); return 0
if __name__ == "__main__": raise SystemExit(main())
