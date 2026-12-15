#!/usr/bin/env python3
from __future__ import annotations
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"core"))
from roi import apply_record

CFG=json.loads((Path(__file__).resolve().parents[1]/"configs/roi_train_dynamic.json").read_text(encoding="utf-8"))
GT_CFG=json.loads((Path(__file__).resolve().parents[1]/"configs/roi_train_gt.json").read_text(encoding="utf-8"))
def rec(rails=True):
    ds=[{"bbox_xyxy":[20,60,80,95],"score":.8,"class_id":2,"class_name":"train"},
        {"bbox_xyxy":[0,0,10,10],"score":.7,"class_id":0,"class_name":"person"}]
    if rails:ds.append({"bbox_xyxy":[10,80,90,100],"score":.9,"class_id":1,"class_name":"rails"})
    return {"scenario":"x","image":"x.jpg","width":100,"height":100,"detections":ds}
hard,dec,_=apply_record(rec(),CFG,"hard"); assert any(x["class_id"]==2 for x in hard["detections"]); assert dec[0]["roi_match"]>0
fallback,dec,_=apply_record(rec(False),CFG,"hard"); assert any(x["class_id"]==2 for x in fallback["detections"]); assert dec[0]["fallback"]
soft,dec,_=apply_record(rec(),CFG,"soft"); assert soft["detections"][1]==rec()["detections"][1]; assert dec[0]["adjusted_score"]<=.8
gt_record=rec(False);gt_record["gt_rails_xyxy"]=[[10,80,90,100]]
gt_hard,dec,regions=apply_record(gt_record,GT_CFG,"hard");assert regions and dec[0]["source"]=="ground_truth";assert any(x["class_id"]==2 for x in gt_hard["detections"])
gt_fallback,dec,_=apply_record(rec(False),GT_CFG,"hard");assert dec[0]["fallback"] and any(x["class_id"]==2 for x in gt_fallback["detections"])
print("ROI checks passed")
