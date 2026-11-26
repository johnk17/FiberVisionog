"""Genuine trained-model ASGI checks. No detector mocks; no physical camera claim."""
import io,json,time,uuid
from fractions import Fraction
from pathlib import Path
import av
from PIL import Image
from fastapi.testclient import TestClient
from backend.main import app
from backend.config import ROOT
from backend.db import Session,Job

def main():
    fixture=ROOT/'runtime/qa';fixture.mkdir(parents=True,exist_ok=True)
    photos=sorted((ROOT/'derived/v1/valid/images').glob('*.jpg'));image=photos[0]
    video=fixture/'fabric-vfr.mp4';times=[round(i*.08+(i//5)*.04,6) for i in range(60)]
    with av.open(str(video),'w') as out:
        stream=out.add_stream('libx264',rate=25);stream.width=460;stream.height=460;stream.pix_fmt='yuv420p';stream.time_base=Fraction(1,90000)
        for idx,t in enumerate(times):
            with Image.open(photos[idx%6]) as im: frame=av.VideoFrame.from_image(im.convert('RGB').resize((460,460)))
            frame.pts=round(t*90000);frame.time_base=Fraction(1,90000)
            for packet in stream.encode(frame):out.mux(packet)
        for packet in stream.encode():out.mux(packet)
    interrupted=str(uuid.uuid4())
    with Session.begin() as s:s.add(Job(id=interrupted,kind='photo',state='running',name='QA interrupted fixture',confidence=.25,progress=0))
    evidence={'test_type':'ASGI integration, genuine trained-model output; no browser or physical camera verification','checks':{}}
    with TestClient(app) as client:
        s=client.get('/api/status').json();assert s['model_ready'],s;evidence['checkpoint_sha256']=s['checkpoint_sha256']
        assert client.get('/api/jobs/'+interrupted).json()['state']=='aborted';evidence['checks']['restart_recovery']='running -> aborted on startup'
        assert client.get('/').status_code==200 and 'FabricVision' in client.get('/').text;evidence['checks']['static_frontend']='HTTP 200, built Vite bundle served'
        def wait(jid):
            for _ in range(600):
                j=client.get('/api/jobs/'+jid).json()
                if j['state'] not in ['queued','running']:return j
                time.sleep(.03)
            raise TimeoutError(jid)
        def submit(path,kind,confidence=.03):
            with path.open('rb') as f:r=client.post('/api/inspect',files={'file':(path.name,f)},data={'kind':kind,'confidence':confidence})
            assert r.status_code==202,r.text;return r.json()['id']
        jid=submit(image,'photo',.001);photo=wait(jid);assert photo['state']=='completed',photo
        assert photo['result']['detections'],'Need genuine nonempty model predictions at low confidence for annotation check'
        content=client.get(f'/api/jobs/{jid}/files/image');assert content.status_code==200;Image.open(io.BytesIO(content.content)).verify();(fixture/'real-annotation.jpg').write_bytes(content.content)
        downloaded=client.get(f'/api/jobs/{jid}/files/json');assert downloaded.json()['checkpoint_sha256']==s['checkpoint_sha256']
        evidence['checks']['photo']={'id':jid,'detections':len(photo['result']['detections']),'inference_ms':photo['result']['inference_ms'],'downloaded':'valid JPEG and JSON, matching checkpoint'}
        empty=wait(submit(image,'photo',1.0));assert empty['state']=='completed' and not empty['result']['detections'];assert empty['result']['message']=='No defect detected. No detection does not guarantee defect-free fabric.';evidence['checks']['empty_result']='Required caution in API result at confidence 1.0'
        bad=fixture/'bad.jpg';bad.write_bytes(b'not an image');bad_job=wait(submit(bad,'photo'));assert bad_job['state']=='failed' and bad_job['error'];assert bad_job['result'] is None;evidence['checks']['invalid_media']='failed with error, not successful empty result'
        jid=submit(video,'video');vid=wait(jid);assert vid['state']=='completed',vid
        mp4=client.get(f'/api/jobs/{jid}/files/video');(fixture/'annotated-vfr.mp4').write_bytes(mp4.content)
        with av.open(io.BytesIO(mp4.content)) as decoded:
            stream=decoded.streams.video[0];assert stream.codec_context.name=='h264';actual=[float(f.pts*f.time_base) for f in decoded.decode(stream)]
        assert len(actual)==len(times),(len(actual),len(times))
        assert all(abs(a-b)<1/90000+1e-6 for a,b in zip(actual,times)),(actual[:10],times[:10])
        ranges=client.get(f'/api/jobs/{jid}/files/video',headers={'Range':'bytes=0-1023'});assert ranges.status_code==206 and len(ranges.content)==1024
        assert client.get(f'/api/jobs/{jid}/files/video',headers={'Range':'bytes=999999999-'}).status_code==416
        evidence['checks']['video']={'id':jid,'frames':len(actual),'timestamp_max_error_s':max(abs(a-b) for a,b in zip(actual,times)),'codec':'h264/yuv420p','range':'206 for bytes 0-1023; 416 outside file','browser_playback':'Not verified','inference_ms_per_frame':vid['result']['inference_ms']}
        with client.websocket_connect('/api/camera?confidence=.001',headers={'origin':'http://127.0.0.1:8000'}) as ws:
            ready=ws.receive_json();camera_id=ready['job_id'];assert ready['type']=='ready'
            frame=image.read_bytes();ws.send_bytes(frame);response=ws.receive_json();assert response['type']=='frame' and response['detections']
            busy=client.post('/api/inspect',files={'file':('x.jpg',frame)},data={'kind':'photo','confidence':.25});assert busy.status_code==409
            for _ in range(15):ws.send_bytes(frame)
            response=ws.receive_json();ws.send_text('stop')
        camera=wait(camera_id);assert camera['state']=='cancelled',camera
        evidence['checks']['camera_protocol']={'id':camera_id,'state':camera['state'],'counters':camera['result']['counters'],'genuine_model':True,'physical_camera':'Not verified','browser_getUserMedia':'Not verified','busy_rejection':409}
        # Malformed camera media is a failed session, never a successful empty frame.
        with client.websocket_connect('/api/camera?confidence=.01',headers={'origin':'http://127.0.0.1:8000'}) as ws:
            bad_camera_id=ws.receive_json()['job_id'];ws.send_bytes(b'invalid JPEG')
            assert ws.receive()['type']=='websocket.close'
        bad_camera=wait(bad_camera_id)
        assert bad_camera['state']=='failed' and bad_camera['error']
        assert not client.get('/api/status').json()['busy']
        evidence['checks']['camera_invalid_media']='failed session with explicit error; inspection slot released'
        jid=submit(video,'video')
        for _ in range(400):
            cur=client.get('/api/jobs/'+jid).json()
            if cur['progress']>0:break
            time.sleep(.01)
        client.post('/api/jobs/'+jid+'/cancel');cancelled=wait(jid);assert cancelled['state']=='cancelled',cancelled
        part=client.get(f'/api/jobs/{jid}/files/video');assert part.status_code==200
        with av.open(io.BytesIO(part.content)) as container:count=sum(1 for _ in container.decode(video=0))
        assert count>0;evidence['checks']['video_cancel']={'id':jid,'state':cancelled['state'],'finalized_decodable_frames':count}
        jid=submit(video,'video');client.post('/api/jobs/'+jid+'/cancel');early=wait(jid)
        assert early['state']=='cancelled',early
        evidence['checks']['video_early_cancel']={'id':jid,'state':early['state'],'frames':early['result']['frame_count']}
        assert client.get('/api/history').json();assert client.get('/api/overview').json()['total']>0
        assert client.post('/api/inspect',files={'file':('x',b'x')},data={'kind':'photo','confidence':0}).status_code==422
        assert client.post('/api/inspect',files={'file':('../../etc/passwd',b'x')},data={'kind':'photo','confidence':.25}).status_code==422
        assert client.post('/api/inspect',headers={'origin':'http://evil.example'},files={'file':('x',b'x')},data={'kind':'photo','confidence':.25}).status_code==403
        assert client.get('/api/status',headers={'host':'evil.example'}).status_code==400
        assert client.post('/api/inspect',content=b'',headers={'content-length':str(1024*1024*1024)}).status_code==413
        evidence['checks']['security']='Invalid thresholds 422, foreign origin 403, foreign Host 400, oversized Content-Length 413; generated UUID filenames'
    evidence['created_utc']=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat();(ROOT/'records/verification.json').write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence,indent=2))
if __name__=='__main__':main()
