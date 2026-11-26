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
