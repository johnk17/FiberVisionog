"""Validation selection first, immutable settings before one final test evaluation."""
import argparse, hashlib, json, os, platform, time
from pathlib import Path
os.environ.setdefault('YOLO_CONFIG_DIR',str(Path('runtime/yolo').resolve()))
os.environ.setdefault('MPLCONFIGDIR',str(Path('runtime/matplotlib').resolve()))
os.environ.setdefault('YOLO_AUTOINSTALL','false')
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils import SETTINGS
SETTINGS.update({'sync':False})
NAMES=['Cut','Hole','Stain','ThreadError']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def iou(a,b):
    lo=np.maximum(a[:2],b[:2]); hi=np.minimum(a[2:],b[2:]); inter=np.maximum(hi-lo,0).prod(); return inter/max(1e-9,(a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-inter)
def select_threshold(model,data,imgsz,device):
    scores={str(t):{'tp':0,'fp':0,'fn':0} for t in [.001,.01,.03,.05,.1,.25,.5,.75]}
    import yaml
    root=Path(yaml.safe_load(Path(data).read_text())['path'])
    predictions=model.predict(source=str(root/'valid/images'),stream=True,conf=.001,iou=.45,imgsz=imgsz,device=device,max_det=100,verbose=False)
    for pred in predictions:
        h,w=pred.orig_shape; labels=[]
        for line in (root/'valid/labels'/f'{Path(pred.path).stem}.txt').read_text().splitlines():
            if not line.strip(): continue
            cls,x,y,bw,bh=map(float,line.split()); labels.append((int(cls),np.array([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])))
        ds=sorted([(int(b.cls.item()),float(b.conf.item()),np.array(b.xyxy[0].tolist())) for b in pred.boxes],key=lambda b:-b[1])
        for threshold,s in scores.items():
            matched=set()
            for cls,confidence,box in ds:
                if confidence<float(threshold): continue
                candidates=[(iou(box,gt),idx) for idx,(c,gt) in enumerate(labels) if cls==c and idx not in matched]
                best=max(candidates,default=(0,-1))
                if best[0]>=.5: s['tp']+=1;matched.add(best[1])
                else: s['fp']+=1
            s['fn']+=len(labels)-len(matched)
    for s in scores.values():
        s['precision']=s['tp']/max(1,s['tp']+s['fp']);s['recall']=s['tp']/max(1,s['tp']+s['fn']);s['f1']=2*s['tp']/max(1,2*s['tp']+s['fp']+s['fn'])
    chosen=max(scores,key=lambda t:(scores[t]['f1'],float(t)))
    return float(chosen),scores
def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['validation','test'],required=True);p.add_argument('--model',default='checkpoints/scratch.pt');p.add_argument('--data',default='derived/v1/data.yaml');p.add_argument('--device',default='cpu');a=p.parse_args()
    torch.set_num_threads(4)
    records=Path('records');lineage=json.loads((records/'lineage.json').read_text());digest=sha(a.model)
    if digest!=lineage['checkpoint_sha256']: raise ValueError('Checkpoint lineage mismatch')
    if (records/'test.json').exists(): raise ValueError('Final test is already recorded. Do not tune or overwrite after seeing test results.')
    imgsz=lineage['config']['imgsz'];model=YOLO(a.model)
    if a.split=='test':
        frozen=json.loads((records/'frozen-settings.json').read_text())
        if frozen['checkpoint_sha256']!=digest or frozen['dataset_version']!=lineage['dataset_version']:raise ValueError('Frozen settings do not match model/dataset')
    started=time.perf_counter()
    metrics=model.val(data=a.data,split='val' if a.split=='validation' else 'test',imgsz=imgsz,batch=8,device=a.device,conf=.001,iou=.45,max_det=100,plots=False,workers=0,project=str(Path('runs/evaluation').resolve()),name=a.split,verbose=False)
    box=metrics.box;per_class=[]
    for cls in range(4):
        idx=list(box.ap_class_index).index(cls) if cls in box.ap_class_index else None
        values=box.class_result(idx) if idx is not None else (0,0,0,0)
        per_class.append(dict(zip(['precision','recall','mAP50','mAP50_95'],map(float,values)),class_id=cls,class_name=NAMES[cls]))
    result={'split':a.split,'checkpoint_sha256':digest,'dataset_version':lineage['dataset_version'],'metrics':dict(zip(['precision','recall','mAP50','mAP50_95'],map(float,box.mean_results()))),'per_class':per_class,'speed_ms_per_image':metrics.speed,'wall_seconds':time.perf_counter()-started,'hardware':platform.platform()+f' / device={a.device} / '+(torch.cuda.get_device_name(0) if a.device!='cpu' and torch.cuda.is_available() else platform.processor()),'settings':{'imgsz':imgsz,'batch':8,'device':a.device,'metric_conf':.001,'nms_iou':.45,'max_det':100},'timing_definition':'Ultralytics speed averages, batch 8. App timing is per request/frame, batch 1, includes prediction and drawing; CPU threads=4.','normal_false_alarm_rate':'Not measured','factory_performance':'Not evaluated'}
    if a.split=='validation':
        if (records/'frozen-settings.json').exists():raise ValueError('Settings already frozen; preserve prior validation')
        confidence,scores=select_threshold(model,a.data,imgsz,a.device)
        result['threshold_selection']=scores
        frozen={'confidence':confidence,'imgsz':imgsz,'nms_iou':.45,'max_det':100,'checkpoint_sha256':digest,'dataset_version':lineage['dataset_version'],'selection':'Maximum micro F1 at IoU .5 on validation only; ties favor higher confidence','frozen_at_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()}
        (records/'frozen-settings.json').write_text(json.dumps(frozen,indent=2))
    else: result['frozen_settings_sha256']=sha(records/'frozen-settings.json')
    (records/f'{a.split}.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
