"""Subprocess fault injection uses real storage errors and the real detector."""
import os,subprocess,sys
from pathlib import Path

def run(env,code):
    p=subprocess.run([sys.executable,'-c',code],env={**os.environ,**env},text=True,capture_output=True)
    assert p.returncode==0,p.stdout+p.stderr

def test_missing_model_is_503(tmp_path):
    run({'FV_MODEL':str(tmp_path/'missing.pt'),'FV_DATABASE_URL':f'sqlite:///{tmp_path}/missing.db'},'''
from fastapi.testclient import TestClient
from backend.main import app
with TestClient(app) as c:
    assert c.get('/api/status').json()['model_ready'] is False
    r=c.post('/api/inspect',files={'file':('x.jpg',b'x')},data={'kind':'photo','confidence':.25})
    assert r.status_code==503
''')
def test_storage_failure_is_507_and_releases_slot(tmp_path):
    blocked=tmp_path/'not-a-directory';blocked.write_text('storage fault fixture')
    run({'FV_STORAGE':str(blocked),'FV_DATABASE_URL':f'sqlite:///{tmp_path}/storage.db'},'''
from fastapi.testclient import TestClient
from backend.main import app
with TestClient(app) as c:
    assert c.get('/api/status').json()['model_ready']
    r=c.post('/api/inspect',files={'file':('x.jpg',b'x')},data={'kind':'photo','confidence':.25})
    assert r.status_code==507,r.text
    assert c.get('/api/status').json()['busy'] is False
    job=c.get('/api/history').json()[0]
    assert job['state']=='failed' and job['error']
''')


def test_invalid_photo_after_ultralytics_import_has_decode_error(tmp_path):
    run({'FV_STORAGE': str(tmp_path/'media'),
         'FV_DATABASE_URL': f'sqlite:///{tmp_path}/invalid-photo.db',
         'YOLO_AUTOINSTALL': 'false'}, '''
import time
import ultralytics.utils.patches
from fastapi.testclient import TestClient
from backend.main import app
with TestClient(app) as c:
    r = c.post('/api/inspect', files={'file': ('broken.jpg', b'invalid jpg')}, data={'kind': 'photo'})
    assert r.status_code == 202, r.text
    job_id = r.json()['id']
    for _ in range(100):
        job = c.get(f'/api/jobs/{job_id}').json()
        if job['state'] == 'failed':
            break
        time.sleep(.03)
    assert job['state'] == 'failed' and 'could not be decoded' in job['error'], job
    assert c.get('/api/status').json()['busy'] is False
''')
def test_infrastructure_smoke_checkpoint_cannot_be_served(tmp_path):
    import json
    from backend.inference import Detector

    path = tmp_path / "best.pt"
    path.write_bytes(b"test fixture")
    (tmp_path / "lineage.json").write_text(json.dumps({"mode": "smoke"}), encoding="utf-8")
    detector = Detector(model_path=path, records=tmp_path)
    detector.load()
    assert detector.model is None
    assert detector.error == "Diagnostic checkpoints cannot be loaded for inspection"


def test_inference_does_not_apply_a_second_fixed_iou_threshold():
    from types import SimpleNamespace

    import numpy as np
    import torch
    from backend.inference import Detector

    detector = Detector()
    detector.names = ["Cut", "Hole"]
    detector.nms_iou = .75
    boxes = torch.tensor([[0, 0, 10, 10, .9, 0], [2, 0, 12, 10, .8, 1]])

    def predict(_image, **options):
        assert options["agnostic_nms"] and options["iou"] == .75
        return [SimpleNamespace(boxes=SimpleNamespace(data=boxes), masks=None)]

    detector.model = SimpleNamespace(predict=predict)
    detections, _ = detector._instances(np.zeros((20, 20, 3), dtype=np.uint8), .5, agnostic_nms=True)
    assert [item["class_id"] for item in detections] == [0, 1]


def test_interrupted_upload_discards_partial_file_and_releases_slot(tmp_path, monkeypatch):
    import asyncio

    import pytest
    from backend import main

    path = tmp_path / "input"
    updates = []

    class InterruptedUpload:
        filename = "example.jpg"
        sent = False

        async def read(self, _size):
            if self.sent:
                raise asyncio.CancelledError
            self.sent = True
            return b"partial jpeg"

        async def close(self):
            pass

    def discard(_job_id):
        assert path.read_bytes() == b"partial jpeg"
        path.unlink()

    monkeypatch.setattr(main.detector, "model", object())
    monkeypatch.setattr(main, "create", lambda *_: "test-job")
    monkeypatch.setattr(main.storage, "file", lambda *_: path)
    monkeypatch.setattr(main.storage, "discard_incomplete", discard)
    monkeypatch.setattr(main, "update", lambda _id, **values: updates.append(values))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(main.inspect(file=InterruptedUpload(), kind="photo", confidence=.25))
    assert updates == [{"state": "aborted", "error": "Inspection upload interrupted"}]
    assert not main.scheduler.gate.locked()
    assert not path.exists()
