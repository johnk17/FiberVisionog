"""Read-only source audit, deterministic leakage removal, polygon -> enclosing box."""
import argparse, hashlib, json, math, shutil, os
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image
import yaml
NAMES = ['Cut', 'Hole', 'Stain', 'ThreadError']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare(source, output, records):
    source, output, records = map(lambda p: Path(p).resolve(), (source, output, records))
    if source == output or source in output.parents: raise ValueError('Derived data must be outside original source')
    if source == records or source in records.parents: raise ValueError('Audit records must be outside original source')
    if output.exists(): raise ValueError('Use a new output directory; never overwrite prepared data')
    records.mkdir(parents=True, exist_ok=True)
    meta = yaml.safe_load((source/'data.yaml').read_text())
    if meta['names'] != NAMES: raise ValueError('Class map does not match required IDs')
    rows=[]; events=[]; counts={}; seen_pixel={}; seen_source={}; overlaps=[]
    # Held-out test has precedence, then validation, then training. No model results used.
    for split in ['test','valid','train']:
        images=sorted(p for p in (source/split/'images').iterdir() if p.suffix.lower() in ['.jpg','.jpeg','.png','.bmp','.webp'])
        labels=set(p.stem for p in (source/split/'labels').glob('*.txt'))
        counts[split]={'images':len(images),'labels':len(labels),'orphan_labels':sorted(labels-{p.stem for p in images}),'accepted':0,'instances':{},'verified_empty_labels':0}
        instances=Counter()
        for p in images:
            label=source/split/'labels'/f'{p.stem}.txt'
            row={'split':split,'file':p.name,'image_sha256':sha(p),'source_id':p.name.split('_jpg.rf.')[0].split('_png.rf.')[0]}
            boxes=[]; reason=None
            try:
                with Image.open(p) as im:
                    im.load(); rgb=im.convert('RGB'); row['size']=list(rgb.size)
                    row['pixel_sha256']=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
                if not label.exists(): raise ValueError('missing label; not assumed normal')
                row['label_sha256']=sha(label)
                for line_no, line in enumerate(label.read_text().splitlines(),1):
                    if not line.strip(): continue
                    parts=list(map(float,line.split())); cls=int(parts[0]); coords=parts[1:]
                    if parts[0]!=cls or cls not in range(4): raise ValueError(f'invalid class line {line_no}')
                    if not all(math.isfinite(v) and 0<=v<=1 for v in coords): raise ValueError(f'coordinates outside [0,1] line {line_no}')
                    if len(coords)==4: x,y,w,h=coords
                    elif len(coords)>=6 and len(coords)%2==0:
                        xs,ys=coords[::2],coords[1::2]; x=(min(xs)+max(xs))/2; y=(min(ys)+max(ys))/2; w=max(xs)-min(xs); h=max(ys)-min(ys)
                        events.append({'split':split,'file':p.name,'line':line_no,'event':'polygon_to_enclosing_box','vertices':len(xs),'box':[cls,x,y,w,h]})
                    else: raise ValueError(f'invalid annotation length line {line_no}')
                    if w<=0 or h<=0 or x-w/2 < -1e-7 or y-h/2 < -1e-7 or x+w/2>1+1e-7 or y+h/2>1+1e-7: raise ValueError(f'invalid box line {line_no}')
                    boxes.append((cls,x,y,w,h))
                key=row['pixel_sha256']; sid=row['source_id']
                if key in seen_pixel or sid in seen_source:
                    previous=seen_pixel.get(key) or seen_source.get(sid)
                    overlaps.append({'excluded':f'{split}/{p.name}','retained':previous,'pixel_match':key in seen_pixel,'source_id_match':sid in seen_source})
                    reason='duplicate pixels or source ID; held-out priority test > valid > train'
                else:
                    seen_pixel[key]=f'{split}/{p.name}'; seen_source[sid]=f'{split}/{p.name}'
            except Exception as e: reason=str(e)
            row['excluded']=reason
            if not reason:
                for folder in ['images','labels']: (output/split/folder).mkdir(parents=True,exist_ok=True)
                shutil.copy2(p, output/split/'images'/p.name)
                (output/split/'labels'/label.name).write_text('\n'.join(' '.join(map(str,b)) for b in boxes)+'\n')
                counts[split]['accepted']+=1; instances.update(b[0] for b in boxes)
                if not boxes: counts[split]['verified_empty_labels']+=1
            else: events.append({'split':split,'file':p.name,'event':'excluded','reason':reason})
            rows.append(row)
        counts[split]['instances']={NAMES[k]:instances[k] for k in range(4)}
    manifest=json.dumps(rows,sort_keys=True,separators=(',',':'))
    digest=hashlib.sha256(manifest.encode()).hexdigest()
    (records/'manifest.json').write_text(json.dumps(rows,indent=2))
    (records/'conversions-exclusions.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
    report={'dataset_version':digest,'source':str(source),'prepared':str(output),'class_names':NAMES,'counts':counts,'overlap_count':len(overlaps),'overlaps':overlaps,'normal_false_alarm_rate':'Not measured','normal_set':'No separately verified normal-image set','policy':'Exact decoded pixels and Roboflow source IDs; test > valid > train. Perceptual near-duplicate detection not performed.'}
    (records/'audit.json').write_text(json.dumps(report,indent=2))
    (output/'data.yaml').write_text(yaml.safe_dump({'path':str(output),'train':'train/images','val':'valid/images','test':'test/images','names':dict(enumerate(NAMES))}))
    print(json.dumps({'counts':counts,'overlap_count':len(overlaps),'dataset_version':digest},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--source',default=os.getenv('FV_DATA','../data')); p.add_argument('--output',default='derived/v1'); p.add_argument('--records',default='records'); a=p.parse_args(); prepare(a.source,a.output,a.records)
