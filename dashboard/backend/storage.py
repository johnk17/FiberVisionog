import json
from pathlib import Path
from .config import STORAGE
class LocalStorage:
    def directory(self,job_id):
        # IDs originate in server UUIDs, never client paths.
        import uuid
        if str(uuid.UUID(job_id))!=job_id: raise ValueError('Invalid job ID')
        p=STORAGE/job_id
        if p.resolve()!=p: raise ValueError('Invalid job storage directory')
        p.mkdir(parents=True,exist_ok=True)
        return p
    def write_json(self,job_id,result):
        p=self.directory(job_id)/'result.json'; tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(result,indent=2)); tmp.replace(p)
    def file(self,job_id,kind):
        names={'input':'input','preview':'preview.jpg','image':'annotated.jpg','video':'annotated.mp4','json':'result.json'}
        return self.directory(job_id)/names[kind]
    def discard_incomplete(self,job_id):
        import uuid
        if str(uuid.UUID(job_id))!=job_id: raise ValueError('Invalid job ID')
        directory=STORAGE/job_id
        if directory.resolve()==directory and directory.is_dir():
            for name in ('input','preview.jpg','annotated.jpg','annotated.mp4','result.json','result.tmp'):
                (directory/name).unlink(missing_ok=True)
storage=LocalStorage()
