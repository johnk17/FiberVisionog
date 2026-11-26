"""Create a local Colab bundle of prepared data + scratch-training source, no secrets."""
from pathlib import Path
import zipfile
root=Path(__file__).resolve().parents[1]
output=root/'runtime/colab-training.zip';output.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
    for relative in ['scripts/train.py','scripts/evaluate.py','scripts/prepare.py','records/audit.json','records/manifest.json','records/conversions-exclusions.jsonl','README.md']:
        p=root/relative
        if p.exists():z.write(p,p.relative_to(root))
    for p in (root/'derived/v1').rglob('*'):
        if p.is_file() and p.suffix in ['.jpg','.jpeg','.png','.txt','.yaml']:z.write(p,p.relative_to(root))
print(output)
