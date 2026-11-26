"""Real localhost HTTP/WebSocket smoke check against the deployed single worker."""
import io,json,time
from pathlib import Path
import httpx,av
from websockets.sync.client import connect
base='http://127.0.0.1:8000'
root=Path(__file__).resolve().parents[1]
checks={}
with httpx.Client(base_url=base,trust_env=False,timeout=30) as client:
    s=client.get('/api/status');s.raise_for_status();assert s.json()['model_ready'];checks['model']=s.json()
    assert client.get('/').status_code==200
    photo=next((root/'derived/v1/valid/images').glob('*.jpg'))
    with photo.open('rb') as f:
        r=client.post('/api/inspect',files={'file':('fabric.jpg',f)},data={'kind':'photo','confidence':.01})
    r.raise_for_status();jid=r.json()['id']
    for _ in range(200):
        job=client.get('/api/jobs/'+jid).json()
        if job['state'] not in ['running','queued']:break
        time.sleep(.05)
    assert job['state']=='completed',job
    assert client.get(f'/api/jobs/{jid}/files/image').status_code==200
    checks['photo']={'id':jid,'state':job['state'],'detections':len(job['result']['detections']),'inference_ms':job['result']['inference_ms']}
    # Previously generated VFR fixture is a recorded file, never a physical camera test.
    video=root/'runtime/qa/fabric-vfr.mp4'
    with video.open('rb') as f:r=client.post('/api/inspect',files={'file':('fabric-vfr.mp4',f)},data={'kind':'video','confidence':.01})
    r.raise_for_status();vid=r.json()['id']
    for _ in range(600):
        job=client.get('/api/jobs/'+vid).json()
        if job['state'] not in ['running','queued']:break
        time.sleep(.03)
    assert job['state']=='completed',job
    rng=client.get(f'/api/jobs/{vid}/files/video',headers={'Range':'bytes=0-511'});assert rng.status_code==206 and len(rng.content)==512
    raw=client.get(f'/api/jobs/{vid}/files/video').content
    with av.open(io.BytesIO(raw)) as container:frames=list(container.decode(video=0))
    assert len(frames)==60
    checks['video']={'id':vid,'state':job['state'],'frames':len(frames),'range_http':206,'browser_playback':'Not verified'}
    with connect('ws://127.0.0.1:8000/api/camera?confidence=.01',origin=base,open_timeout=10,max_size=8*1024*1024,proxy=None) as ws:
        ready=json.loads(ws.recv(timeout=10));cid=ready['job_id'];ws.send(photo.read_bytes());frame=json.loads(ws.recv(timeout=20));assert frame['type']=='frame'
        ws.send('stop')
        # Wait for server's normal close, rather than leaving inference in flight.
        try:
            while True:ws.recv(timeout=10)
        except __import__('websockets').exceptions.ConnectionClosedOK:pass
    for _ in range(100):
        cam=client.get('/api/jobs/'+cid).json()
        if cam['state']!='running':break
        time.sleep(.03)
    assert cam['state']=='cancelled',cam
    checks['camera_protocol']={'id':cid,'state':cam['state'],'counters':cam['result']['counters'],'browser_and_physical_camera':'Not verified'}
    assert not client.get('/api/status').json()['busy']
checks['verification_scope']='Real localhost HTTP + WebSocket + genuine checkpoint. No browser UI or physical camera claim.'
(root/'records/live-verification.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))
