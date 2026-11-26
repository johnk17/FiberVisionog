"""Train and evaluate a separate clean/defective classifier on detector features."""

import argparse
import json
from pathlib import Path

import numpy as np

from .acquire import sha256
from .assess import ratio
from .fit import write_json

LAYERS = (4,6,10)


def features(model, root, rows, size, device):
    import torch

    result = []
    for start in range(0,len(rows),16):
        images = [str(root / row["output"]) for row in rows[start:start+16]]
        vectors = model.embed(images,embed=list(LAYERS),imgsz=size,device=device,rect=False,verbose=False)
        result.extend(vector.detach().cpu().float() for vector in vectors)
    if len(result)!=len(rows):
        raise ValueError("The feature extractor did not return one vector per image.")
    return torch.stack(result)


def classification(scores, labels, threshold):
    predicted=scores>=threshold
    tp=int(np.sum(predicted & labels))
    fp=int(np.sum(predicted & ~labels))
    fn=int(np.sum(~predicted & labels))
    tn=int(np.sum(~predicted & ~labels))
    return {
        "confidence_threshold": threshold, "confusion_labels":["Defect-free","Defective"],
        "confusion_matrix":[[tn,fp],[fn,tp]],
        "defective_precision":ratio(tp,tp+fp),"defective_recall":ratio(tp,tp+fn),
        "defective_f1":ratio(2*tp,2*tp+fp+fn),
        "clean_f1":ratio(2*tn,2*tn+fp+fn),
        "false_alarm_rate":ratio(fp,fp+tn),"false_clear_rate":ratio(fn,fn+tp),
    }


def fit_probe(x, y, penalty):
    import torch

    head=torch.nn.Linear(x.shape[1],1)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    positive_weight=(len(y)-y.sum())/y.sum()
    optimizer=torch.optim.LBFGS(head.parameters(),max_iter=70,line_search_fn="strong_wolfe")

    def update():
        optimizer.zero_grad()
        loss=torch.nn.functional.binary_cross_entropy_with_logits(
            head(x).squeeze(1),y,pos_weight=positive_weight,
        )+penalty*head.weight.square().mean()
        loss.backward()
        return loss

    optimizer.step(update)
    return head


def clean_evidence(scores, labels, cutoff):
    selected=scores<cutoff
    correct=int((selected & ~labels).sum())
    incorrect=int((selected & labels).sum())
    return {"correct":correct,"incorrect":incorrect,"precision":ratio(correct,correct+incorrect),
            "false_clear_rate":ratio(incorrect,int(labels.sum()))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--device",default="cpu")
    args=parser.parse_args()

    import torch
    from ultralytics import YOLO

    torch.set_num_threads(4)
    run=args.run.resolve()
    dataset=args.dataset.resolve()
    output=run/"quality.json"
    if output.exists():
        raise ValueError("A held-out quality evaluation already exists for this run.")
    lineage=json.loads((run/"lineage.json").read_text())
    checkpoint=run/lineage["checkpoint"]
    if sha256(checkpoint)!=lineage["checkpoint_sha256"]:
        raise ValueError("Detector checkpoint mismatch.")
    audit=json.loads((dataset/"audit.json").read_text())
    rows=[json.loads(line) for line in (dataset/"manifest.jsonl").read_text().splitlines()]
    partitions={split:[row for row in rows if row["output"] and row["split"]==split] for split in ("train","valid","test")}
    labels={split:np.asarray([not row["clean"] for row in values]) for split,values in partitions.items()}
    for split, values in labels.items():
        if not values.any() or values.all():
            raise ValueError(f"Binary quality training requires real clean and defective images in {split}.")
    model=YOLO(str(checkpoint))
    size=lineage["config"]["imgsz"]
    train=features(model,dataset,partitions["train"],size,args.device)
    valid=features(model,dataset,partitions["valid"],size,args.device)
    mean,scale=train.mean(0),train.std(0).clamp(min=.01)
    train,valid=(train-mean)/scale,(valid-mean)/scale
    y=torch.tensor(labels["train"],dtype=torch.float32)

    candidates=[]
    for penalty in (.1,1.,10.):
        head=fit_probe(train,y,penalty)
        scores=torch.sigmoid(head(valid).squeeze(1)).detach().numpy()
        for threshold in (.15,.25,.35,.45,.50,.55,.65,.75,.85):
            evidence=classification(scores,labels["valid"],threshold)
            macro=((evidence["clean_f1"] or 0)+(evidence["defective_f1"] or 0))/2
            candidates.append((macro,threshold,penalty,head,scores,evidence))
    _,threshold,penalty,head,validation_scores,validation=max(candidates,key=lambda row:row[:3])

    possible=[]
    for cutoff in (.005,.01,.02,.03,.05,.075,.10,.15,.20):
        if cutoff>threshold:
            continue
        evidence=clean_evidence(validation_scores,labels["valid"],cutoff)
        if evidence["correct"]>=20 and evidence["precision"]>=.90 and evidence["false_clear_rate"]<=.02:
            possible.append((evidence["correct"],-evidence["incorrect"],cutoff,evidence))
    _,_,cutoff,clean_validation=max(possible) if possible else (None,None,None,None)

    test=features(model,dataset,partitions["test"],size,args.device)
    test_scores=torch.sigmoid(head((test-mean)/scale).squeeze(1)).detach().numpy()
    test_evidence=classification(test_scores,labels["test"],threshold)
    clean_test=clean_evidence(test_scores,labels["test"],cutoff) if cutoff is not None else None
    available=bool(clean_test and clean_test["correct"]>=20 and clean_test["precision"]>=.90 and clean_test["false_clear_rate"]<=.02)
    result={
        "architecture":"Logistic classifier on frozen YOLO detection features",
        "classes":["Defect-free","Defective"],"layers":list(LAYERS),"imgsz":size,
        "checkpoint_sha256":lineage["checkpoint_sha256"],"dataset_version":audit["dataset_version"],
        "regularization":penalty,"validation":validation,"test":test_evidence,
        "clean_threshold":cutoff,"clean_validation":clean_validation,"clean_test":clean_test,
        "clearance_supported":available,
        "scope":"Clean controls come from AITEX. Split by fabric family; independent strips and crops are related.",
        "weights":head.weight.detach().flatten().tolist(),"bias":head.bias.item(),
        "feature_mean":mean.tolist(),"feature_scale":scale.tolist(),
    }
    write_json(output,result)
    print(json.dumps({key:result[key] for key in ("validation","test","clean_validation","clean_test","clearance_supported")},indent=2))


if __name__=="__main__":
    main()
