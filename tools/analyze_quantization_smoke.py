#!/usr/bin/env python3
"""Validate FP16/INT8 smoke evidence and record tensor precision metadata."""
from __future__ import annotations
import argparse,json
from pathlib import Path

TYPES={0:"FLOAT32",1:"FLOAT16",2:"INT8",3:"UINT8",4:"INT16",5:"UINT16",6:"INT32",7:"UINT32",8:"INT64",9:"BOOL",10:"INT4"}
QUANT={0:"NONE",1:"DFP",2:"AFFINE_ASYMMETRIC"}

def decorate(item):
    return {**item,"dtype_name":TYPES.get(item.get("dtype"),f"UNKNOWN_{item.get('dtype')}"),"quantization_name":QUANT.get(item.get("quantization"),f"UNKNOWN_{item.get('quantization')}")}

def main():
    p=argparse.ArgumentParser();p.add_argument("--input",required=True,type=Path);p.add_argument("--output",required=True,type=Path);a=p.parse_args()
    data=json.loads(a.input.read_text(encoding="utf-8"))
    if data.get("errors"):raise RuntimeError(data["errors"])
    models={item["id"]:item for item in data["models"]}
    if set(models)!={"fp16","int8"}:raise ValueError(f"Expected fp16/int8, got {sorted(models)}")
    image_names={key:[item["image"] for item in value["images"]] for key,value in models.items()}
    if image_names["fp16"]!=image_names["int8"]:raise ValueError("FP16 and INT8 smoke image lists differ")
    for model in models.values():
        for image in model["images"]:
            if image["input_dtype"]!="uint8":raise ValueError(f"Unexpected input dtype: {image['input_dtype']}")
            for output in image["outputs"]:
                if output["dtype"]!="float32" or output["finite_fraction"]!=1.0:raise ValueError(f"Invalid runtime output: {output}")
    report={
      "status":"valid","images":image_names["fp16"],
      "runtime_output_policy":"rknn_outputs_get(want_float=1): Runtime returns float32; manual dequantization is forbidden",
      "mixed_precision_note":"External tensor attributes do not prove that every internal operation is INT8; inspect the Toolkit2 conversion log.",
      "models":{key:{"input_attributes":[decorate(x) for x in value["input_attributes"]],"output_attributes":[decorate(x) for x in value["output_attributes"]],"mean_inference_ms":sum(x["timings_ms"]["inference"] for x in value["images"])/len(value["images"]),"detections_per_image":[len(x["predictions"]) for x in value["images"]]} for key,value in models.items()}
    }
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(json.dumps(report,ensure_ascii=False,indent=2));return 0
if __name__=="__main__":raise SystemExit(main())
