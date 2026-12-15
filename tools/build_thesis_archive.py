#!/usr/bin/env python3
"""Create a compact, auditable archive without models, images or predictions."""
from __future__ import annotations
import argparse, hashlib, json, zipfile
from pathlib import Path

ALLOWED={"manifest.json","metrics.json","metrics_summary.csv","class_metrics.csv","group_metrics.csv","pr_curves.csv","summary.json","summary_timing.csv","summary_quality.csv","summary_classes.csv","summary_scenarios.csv"}
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument("--output",type=Path,default=Path("03_RESOLUTION_THESIS_DATA.zip"));p.add_argument("--force",action="store_true");a=p.parse_args();root=a.root.resolve();out=a.output.resolve()
    if out.exists() and not a.force:raise FileExistsError(f"Refusing to overwrite {out}; use --force")
    files=[]
    for name in ("README.md","RESEARCH_LOG.md","SOURCES.md","AGENTS.md","requirements.txt"):
        if (root/name).is_file():files.append(root/name)
    for folder in ("core","configs","scripts","tools","docs","experiments","reports"):
        if (root/folder).is_dir():files += [p for p in (root/folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    results=root/"results/03_resolution"
    if results.is_dir():files += [p for p in results.rglob("*") if p.is_file() and p.name in ALLOWED]
    files=sorted(set(files));manifest=[]
    with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for path in files:
            arc=path.relative_to(root).as_posix();data=path.read_bytes();z.writestr(arc,data);manifest.append({"path":arc,"size":len(data),"sha256":hashlib.sha256(data).hexdigest()})
        z.writestr("ARCHIVE_MANIFEST.json",json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    print(f"Created {out} ({out.stat().st_size} bytes, {len(files)} files)");return 0
if __name__=="__main__":raise SystemExit(main())
