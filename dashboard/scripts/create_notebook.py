"""Generate the delivered, self-contained Colab scratch-training notebook."""
import json
from pathlib import Path
cells=[]
def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
def code(s):cells.append({'cell_type':'code','metadata':{},'source':s.splitlines(True),'execution_count':None,'outputs':[]})
md('''# FabricVision · scratch training on Colab
Use a free GPU runtime if available (Runtime → Change runtime type → T4 GPU). No paid service is required; free CUDA availability is not guaranteed. This notebook has not been executed in Colab during local delivery.

Create the upload bundle locally from `dashboard/`: `uv run scripts/package_training.py`. Upload only `dashboard/runtime/colab-training.zip`, which contains prepared public dataset files and training scripts. It contains no keys or runtime history. Dataset: Roboflow Fabric defect detection v2, CC BY 4.0; preserve attribution.

The architecture is `yolov8n.yaml`, initialized randomly, with `pretrained=False`, `amp=False`, and an external-checkpoint read guard. There is no teacher, pretrained backbone, or distillation. Colab's installed CUDA-compatible **torch and torchvision are retained**, rather than importing the macOS uv lock. Dependency versions and hashes are captured for the new lineage. This is a new experiment; do not reuse the local run's final test results to tune it.''')
code('''import sys, subprocess, torch, torchvision
print("Python", sys.version, "torch", torch.__version__, "torchvision", torchvision.__version__)
assert torch.cuda.is_available(), "Select a CUDA GPU runtime before training"
print(torch.cuda.get_device_name(0))
# These requirements do not request a torch replacement; compatible Colab installs stay installed.
subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics==8.4.203", "pyyaml", "pillow"])
''')
code('''from google.colab import files
from pathlib import Path
import zipfile, os
uploaded = files.upload()
assert len(uploaded) == 1 and next(iter(uploaded)).endswith(".zip")
workspace = Path("/content/fabricvision"); workspace.mkdir(exist_ok=True)
with zipfile.ZipFile(next(iter(uploaded))) as archive:
    for item in archive.infolist():
        target=(workspace/item.filename).resolve()
        assert workspace.resolve() in target.parents, "Unsafe archive path"
    archive.extractall(workspace)
os.chdir(workspace)
import yaml
p=Path("derived/v1/data.yaml"); data=yaml.safe_load(p.read_text()); data["path"]=str((workspace/"derived/v1").resolve()); p.write_text(yaml.safe_dump(data))
# The source audit version stays the same; data YAML has a new path and a new hash.
''')
code('''import subprocess, sys, os
os.environ["YOLO_AUTOINSTALL"]="false"
os.environ["MPLCONFIGDIR"]=str(Path("runtime/matplotlib").resolve())
subprocess.check_call([sys.executable, "scripts/train.py", "--model", "yolov8n.yaml", "--epochs", "100", "--imgsz", "640", "--batch", "8", "--device", "0", "--name", "scratch-colab-100", "--seed", "42"])
''')
md('''## Freeze validation settings before the final test
Run these cells in order once. The evaluator refuses to overwrite an existing final test record. Architecture, epoch budget, image size and seed above are fixed before this experiment's test evaluation. Inference threshold is selected by micro F1 on validation only. Do not tune after observing test results. No separately verified normal-image set is bundled; false-alarm rate remains **Not measured**.''')
code('''subprocess.check_call([sys.executable, "scripts/evaluate.py", "--split", "validation", "--device", "0"])
print(Path("records/frozen-settings.json").read_text())
''')
code('''subprocess.check_call([sys.executable, "scripts/evaluate.py", "--split", "test", "--device", "0"])
print(Path("records/test.json").read_text())
''')
code('''import shutil
with zipfile.ZipFile("fabricvision-trained.zip","w",zipfile.ZIP_DEFLATED) as z:
    for folder in ["checkpoints", "records"]:
        for file in Path(folder).rglob("*"):
            if file.is_file(): z.write(file)
    for file in Path("runs/scratch-colab-100").glob("*"):
        if file.is_file(): z.write(file)
files.download("fabricvision-trained.zip")
''')
md('''Keep each run and its records together. To serve a new checkpoint, copy its matching lineage, validation, frozen settings, and test records as an explicit model release; do not mix a Colab checkpoint with local metrics. Keep generated checkpoints and archives out of Git. The local app reads `records/lineage.json` and verifies checkpoint SHA256. Resume is not implemented in this entry point; start a uniquely named scratch run or extend it with a lineage-verified resume workflow before using resume.''')
Path('notebooks/scratch-colab.ipynb').write_text(json.dumps({'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'accelerator':'GPU','colab':{'provenance':[]}},'nbformat':4,'nbformat_minor':5},indent=2))
