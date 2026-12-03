import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def envpath(key,default): return Path(os.getenv(key,str(default))).expanduser().resolve()
STORAGE=envpath('FV_STORAGE',ROOT/'runtime/storage')
DATABASE=os.getenv('FV_DATABASE_URL',f'sqlite:///{ROOT / "runtime/fabricvision.db"}')
RELEASE=envpath('FV_RELEASE',ROOT/'records') if os.getenv('FV_RELEASE') else None
COMBINED_V2_DEMO=envpath('FV_COMBINED_V2_DEMO',ROOT/'runtime/combined-v2/demo') if os.getenv('FV_COMBINED_V2_DEMO') else None
MODEL=RELEASE/'weights/best.pt' if RELEASE else envpath('FV_MODEL',ROOT/'checkpoints/scratch.pt')
RECORDS=RELEASE if RELEASE else envpath('FV_RECORDS',ROOT/'records')
BOUNDARY_MODEL=envpath('FV_BOUNDARY_MODEL',ROOT/'checkpoints/boundary.pt') if os.getenv('FV_BOUNDARY_MODEL') else None
BOUNDARY_RECORDS=envpath('FV_BOUNDARY_RECORDS',ROOT/'records') if BOUNDARY_MODEL else None
BOUNDARY_CLASSES=tuple(name.strip() for name in os.getenv('FV_BOUNDARY_CLASSES','').split(',') if name.strip())
DATA=envpath('FV_DATA',ROOT.parent/'data')
DEVICE=os.getenv('FV_DEVICE','cpu')
LOCAL_ORIGINS=frozenset(
    f'http://{host}:{port}'
    for host in ('127.0.0.1','localhost')
    for port in (int(os.getenv('FV_PORT','8000')),5173)
)
MAX_UPLOAD=int(os.getenv('FV_MAX_UPLOAD_MB','100'))*1024*1024
MAX_DURATION=float(os.getenv('FV_MAX_DURATION','60'))
MAX_FRAMES=int(os.getenv('FV_MAX_FRAMES','3000'))
MAX_PIXELS=int(os.getenv('FV_MAX_PIXELS','24000000'))
MAX_CAMERA_BYTES=4*1024*1024
NAMES=['Cut','Hole','Stain','ThreadError']
DEFECT_TAXONOMY=(*NAMES,'Weaving','Surface','Needle Mark','Missing Yarn')
MODEL_DEFECT_CLASSES=(*DEFECT_TAXONOMY,'LooseThread','BrokenThread','BrokenStitch','SkippedStitch',
                      'StitchSagging','SeamDefect','OpenSeam','FrayedEdge','Snag','Knot','RawEdge','OpenStitch',
                      'DamagedSelvedge')
GRADE_RULES=envpath('FV_GRADE_RULES',ROOT/'grade-rules.json')
EMPTY='No defect detected. No detection does not guarantee defect-free fabric.'
