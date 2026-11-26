"""Scratch-only entry. Checkpoint inputs intentionally rejected (including --model *.pt)."""
import argparse, hashlib, importlib.metadata, json, os, platform, random, sys
from pathlib import Path
os.environ.setdefault('YOLO_CONFIG_DIR',str(Path('runtime/yolo').resolve()))
os.environ.setdefault('WANDB_MODE','disabled')
os.environ.setdefault('YOLO_AUTOINSTALL','false')
os.environ.setdefault('MPLCONFIGDIR',str(Path('runtime/matplotlib').resolve()))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate_model(model):
    if model != 'yolov8n.yaml': raise ValueError('Only yolov8n.yaml is allowed; pretrained checkpoint input rejected')
def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default='yolov8n.yaml'); p.add_argument('--data',default='derived/v1/data.yaml'); p.add_argument('--epochs',type=int,default=100); p.add_argument('--imgsz',type=int,default=640); p.add_argument('--batch',type=int,default=8); p.add_argument('--device',default='cpu'); p.add_argument('--name',default='scratch'); p.add_argument('--seed',type=int,default=42); a=p.parse_args(); validate_model(a.model)
    import numpy as np, torch, ultralytics
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS
    torch.set_num_threads(4); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    SETTINGS.update({'sync':False,'wandb':False,'comet':False,'mlflow':False,'tensorboard':False})
    root=Path('runs')/a.name
    if root.exists(): raise ValueError('Run already exists; use a unique name to preserve lineage')
    root.mkdir(parents=True)
    # Guard all torch checkpoint reads during construction and training setup. Our own
    # best/last files may be reloaded by trainer finalization; external weights may not.
    original_load=torch.load; reads=[]
    def guarded_load(f,*args,**kwargs):
        path=Path(f).resolve() if isinstance(f,(str,Path)) else None
        if path is None or root.resolve() not in path.parents: raise RuntimeError(f'External checkpoint load forbidden: {path}')
        reads.append(str(path)); return original_load(f,*args,**kwargs)
    torch.load=guarded_load
    def forbidden_pretrained_url(*args,**kwargs): raise RuntimeError('External pretrained URL loading forbidden')
    torch.hub.load_state_dict_from_url=forbidden_pretrained_url
    model=YOLO(a.model)
    init=hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes() for t in model.model.state_dict().values())).hexdigest()
    audit=json.loads(Path('records/audit.json').read_text())
    config=dict(data=str(Path(a.data).resolve()),epochs=a.epochs,imgsz=a.imgsz,batch=a.batch,device=a.device,seed=a.seed,pretrained=False,amp=False,workers=0,cache=False,optimizer='AdamW',lr0=0.003,deterministic=True,project=str(Path('runs').resolve()),name=a.name,exist_ok=True,plots=False,save=True,val=True,close_mosaic=0)
    lineage={'initialization':'random, YOLO(yolov8n.yaml), pretrained=False, no teacher/backbone weights','initial_state_sha256':init,'seed':a.seed,'dataset_version':audit['dataset_version'],'data_yaml_sha256':sha(a.data),'config':config,'config_sha256':hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),'versions':{v:importlib.metadata.version(v) for v in ['torch','torchvision','ultralytics','numpy']},'platform':platform.platform(),'hardware':platform.processor(),'architecture_sha256':sha(Path(ultralytics.__file__).parent/'cfg/models/v8/yolov8.yaml'),'external_checkpoint_reads':[]}
    (root/'lineage.json').write_text(json.dumps(lineage,indent=2))
    def record_actual_initialization(trainer):
        lineage['training_initial_state_sha256']=hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes() for t in trainer.model.state_dict().values())).hexdigest()
        lineage['actual_device']=str(trainer.device)
        lineage['dependency_lock_sha256']=sha('uv.lock') if Path('uv.lock').exists() else None
        lineage['versions']={d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']}
        (root/'lineage.json').write_text(json.dumps(lineage,indent=2))
    model.add_callback('on_pretrain_routine_end',record_actual_initialization)
    try:
        model.train(**config)
        checkpoint=root/'weights/best.pt'
        lineage.update(checkpoint_sha256=sha(checkpoint),checkpoint=str(checkpoint.resolve()),checkpoint_reads=reads,status='completed')
        Path('checkpoints').mkdir(exist_ok=True)
        import shutil
        shutil.copy2(checkpoint,'checkpoints/scratch.pt'); Path('records/lineage.json').write_text(json.dumps(lineage,indent=2))
    except Exception as e:
        lineage.update(status='failed',error=str(e),checkpoint_reads=reads); raise
    finally: (root/'lineage.json').write_text(json.dumps(lineage,indent=2))
if __name__=='__main__': main()
