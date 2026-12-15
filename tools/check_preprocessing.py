#!/usr/bin/env python3
"""Fast deterministic checks; no RKNN model or dataset is required."""
from __future__ import annotations
import json,sys
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"core"))
from preprocessing import letterbox_rgb_uint8_with_timing

def legacy(image,size,color=114):
    h,w=image.shape[:2];ratio=min(size/w,size/h);rw=round(w*ratio);rh=round(h*ratio);left=(size-rw)//2;top=(size-rh)//2
    resized=cv2.resize(image,(rw,rh),interpolation=cv2.INTER_LINEAR);padded=cv2.copyMakeBorder(resized,top,size-rh-top,left,size-rw-left,cv2.BORDER_CONSTANT,value=(color,color,color));return np.ascontiguousarray(cv2.cvtColor(padded,cv2.COLOR_BGR2RGB)[None])
def main():
    rng=np.random.default_rng(3588);image=rng.integers(0,256,size=(377,811,3),dtype=np.uint8);expected=legacy(image,512)
    methods={}
    for name in ("baseline","gamma","clahe","dcp"):
        cfg=json.loads((ROOT/f"configs/preprocessing_{name}.json").read_text(encoding="utf-8"))["models"][0]["enhancement"];array,transform,times,resized=letterbox_rgb_uint8_with_timing(image,512,enhancement=cfg,return_resized=True)
        assert array.shape==(1,512,512,3) and array.dtype==np.uint8 and resized.dtype==np.uint8
        assert np.isfinite(array).all() and abs(times["enhancement_ms"]+times["standard_preprocess_ms"]-times["preprocess_ms"])<1e-6
        assert transform.source_width==811 and transform.source_height==377
        assert np.all(array[0,:transform.top,:,:]==114),f"padding changed for {name}"
        methods[name]=times
        if name=="baseline":assert np.array_equal(array,expected),"baseline differs from legacy letterbox"
    print(json.dumps({"status":"OK","baseline_bit_exact":True,"methods":methods},indent=2));return 0
if __name__=="__main__":raise SystemExit(main())
