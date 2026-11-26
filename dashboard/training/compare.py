"""Select a deployment candidate using a shared validation set only."""

import argparse
import json
from pathlib import Path

import yaml

from .acquire import sha256
from .fit import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--audit",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("runs",nargs="+",type=Path)
    args=parser.parse_args()

    import torch
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS

    torch.set_num_threads(4)
    SETTINGS.update({"sync":False})
    audit=json.loads(args.audit.read_text())
    data=yaml.safe_load(args.data.read_text())
    names=data["names"]
    if isinstance(names,dict):
        names=[names[index] for index in range(len(names))]
    if names!=audit["class_names"]:
        raise ValueError("Comparison data and audit class maps differ.")
    if args.output.exists():
        raise ValueError("Candidate selection already exists.")

    results=[]
    for directory in args.runs:
        directory=directory.resolve()
        lineage=json.loads((directory/"lineage.json").read_text())
        checkpoint=directory/lineage["checkpoint"]
        if lineage["status"]!="completed" or sha256(checkpoint)!=lineage["checkpoint_sha256"]:
            raise ValueError(f"Unverified candidate: {directory}")
        model=YOLO(str(checkpoint))
        if list(model.names.values())!=names:
            raise ValueError("Candidates must cover the same defect classes.")
        summary=model.val(data=str(args.data.resolve()),split="val",imgsz=lineage["config"]["imgsz"],
                          batch=8,device=args.device,conf=.001,iou=.45,max_det=100,plots=False,
                          workers=0,project=str(directory/"metrics"),name="shared-validation",verbose=False)
        results.append({"run":str(directory),"checkpoint":lineage["checkpoint_sha256"],
                        "imgsz":lineage["config"]["imgsz"],"mAP50":float(summary.box.map50),
                        "mAP50_95":float(summary.box.map),"speed_ms_per_image":summary.speed})
    selected=max(results,key=lambda run:(run["mAP50_95"],run["mAP50"]))
    report={"dataset_version":audit["dataset_version"],"criterion":"Shared-validation mAP50–95, then mAP50",
            "candidates":results,"selected":selected}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
