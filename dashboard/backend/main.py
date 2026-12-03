import asyncio, base64, contextlib, csv, io, json, logging, os, time, uuid
from collections import Counter
import anyio
from contextlib import asynccontextmanager
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from PIL.Image import open as open_media_image
from alembic.config import Config
from alembic import command
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from sqlalchemy import select, update as sqlupdate, func
from sqlalchemy.orm import defer
from .config import *
from .db import Session, Job, serialize, update
from .storage import storage
from .jobs import scheduler
from .inference import detector
from .geometry import compact_frame_instances
from .garment_review import garment_review
from .reporting import summarize
from .tracking import DefectTracker

log=logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app):
    app.state.stopping=False
    command.upgrade(Config(str(ROOT/'alembic.ini')),'head')
    with Session.begin() as s:
        interrupted=list(s.scalars(select(Job.id).where(Job.state.in_(['queued','running']))))
        s.execute(sqlupdate(Job).where(Job.state.in_(['queued','running'])).values(state='aborted',error='Inspection interrupted by application restart'))
    for job_id in interrupted:
        try: storage.discard_incomplete(job_id)
        except OSError: log.exception('Could not clean up interrupted inspection %s',job_id)
    await asyncio.to_thread(detector.load)
    try:
        yield
    finally:
        app.state.stopping=True
        for stop in list(scheduler.cancel.values()): stop.set()
        with anyio.CancelScope(shield=True):
            await asyncio.to_thread(scheduler.pool.shutdown,wait=True)
            await asyncio.to_thread(garment_review.close)
app=FastAPI(title='FabricVision',lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','testserver'])
class UploadLimit:
    def __init__(self,app): self.app=app
    async def __call__(self,scope,receive,send):
        if scope['type']!='http': return await self.app(scope,receive,send)
        headers=dict(scope['headers']); origin=headers.get(b'origin',b'').decode()
        if origin and origin not in LOCAL_ORIGINS:
            return await JSONResponse({'detail':'Untrusted origin'},403)(scope,receive,send)
        limit=MAX_UPLOAD+1024*1024
        try:
            if int(headers.get(b'content-length',b'0'))>limit: return await JSONResponse({'detail':'Upload exceeds size limit'},413)(scope,receive,send)
        except ValueError: return await JSONResponse({'detail':'Invalid content length'},400)(scope,receive,send)
        used=0
        async def limited():
            nonlocal used
            message=await receive(); used+=len(message.get('body',b''))
            if used>limit: raise HTTPException(413,'Upload exceeds size limit')
            return message
        await self.app(scope,limited,send)
app.add_middleware(UploadLimit)
class CameraDisconnected(Exception): pass
def record(job_id):
    try: uuid.UUID(job_id)
    except ValueError: raise HTTPException(404,'Unknown job')
    with Session() as s:
        j=s.get(Job,job_id)
        if not j: raise HTTPException(404,'Unknown job')
        return serialize(j)
def create(kind,name,confidence):
    job_id=str(uuid.uuid4())
    with Session.begin() as s: s.add(Job(id=job_id,kind=kind,state='queued',name=Path(name).name[:160],confidence=confidence,checkpoint=detector.checkpoint))
    return job_id
@app.get('/api/status')
def status():
    return {**detector.model_info(),'server_pid':os.getpid(),'model_ready':detector.model is not None,'model_error':detector.error,'checkpoint_sha256':detector.checkpoint,'busy':scheduler.gate.locked(),'unsupported_classes':[name for name in DEFECT_TAXONOMY if name not in detector.names],'initialization':detector.initialization,'clean_assessment_available':detector.clean_assessment_available,'garment_review_ready':garment_review.ready and not detector.demo,'confidence':detector.confidence,'device':DEVICE,'imgsz':detector.imgsz,'limits':{'upload_mb':MAX_UPLOAD//1024//1024,'video_seconds':MAX_DURATION,'frames':MAX_FRAMES,'camera_bytes':MAX_CAMERA_BYTES}}
@app.get('/api/history')
def history():
    with Session() as s:
        # History lists metadata only; loading every video's frame results would
        # turn a bounded list into an enormous response.
        return [{c.name:getattr(j,c.name) for c in j.__table__.columns if c.name!='result'} for j in s.scalars(select(Job).options(defer(Job.result)).order_by(Job.created.desc()).limit(200))]
@app.get('/api/overview')
def overview():
    with Session() as s:
        states=dict(s.execute(select(Job.state,func.count()).group_by(Job.state)).all())
        decisions, classes=Counter(),Counter()
        for summary in s.scalars(select(Job.summary).where(Job.state.in_(['completed','cancelled']))):
            if summary:
                decisions[summary['status']]+=1
                classes.update(summary['class_counts'])
        return {'states':states,'total':sum(states.values()),'decisions':dict(decisions),'class_counts':dict(classes)}
@app.get('/api/evaluation')
def evaluation():
    if RELEASE and not detector.demo and not detector.model:
        raise HTTPException(409, "The selected FabriD release did not pass deployment verification.")
    records=detector.records
    if detector.demo:
        frozen, validation, test=detector.demo_evidence or (None,None,None)
        result={'frozen-settings':frozen,'validation':validation,'test':test}
        names=('audit','lineage') if frozen else ()
    else:
        result={}
        names=('audit','lineage','validation','frozen-settings','test','comparison')
    for name in names:
        path=records/f'{name}.json'
        result[name]=json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
    # Avoid returning huge overlap lists in the dashboard.
    if result.get('audit'): result['audit'].pop('overlaps',None)
    result['quality']=detector.quality_evidence
    if detector.boundary and detector.boundary.checkpoint:
        path=detector.boundary.records/'test.json'
        result['boundary_test']=json.loads(path.read_text(encoding='utf-8'))
    progress=records/'results.csv'
    if progress.is_file() and (not detector.demo or detector.checkpoint):
        with progress.open(newline='') as stream:
            result['training_history']=list(csv.DictReader(stream))
    return result
@app.get('/api/model/report')
def model_report():
    path=detector.records/'evaluation.png'
    if detector.demo and not (detector.demo_evidence and detector.demo_evidence[2]):
        raise HTTPException(404,'No independent Combined V2 report is available')
    if not detector.checkpoint or not path.is_file(): raise HTTPException(404,'No model report is available')
    return FileResponse(path,media_type='image/png')
@app.get('/api/jobs/{job_id}')
def get_job(job_id:str):
    job=record(job_id)
    result=job['result']
    if result and result.get('tracking'):
        result.pop('frames',None)
        result['tracking'].pop('tracks',None)
    return job
@app.get('/api/jobs/{job_id}/frames')
def job_frames(job_id:str,offset:int=Query(0,ge=0),limit:int=Query(20,ge=1,le=60)):
    result=record(job_id)['result'] or {}
    frames=result.get('frames')
    if frames is None: raise HTTPException(404,'No video frames are available')
    return {'total':len(frames),'offset':offset,'frames':frames[offset:offset+limit]}
@app.post('/api/jobs/{job_id}/cancel')
def cancel(job_id:str):
    j=record(job_id)
    if j['state'] in ['completed','cancelled','failed','aborted']: return j
    stop=scheduler.cancel.get(job_id)
    if stop: stop.set()
    return {'id':job_id,'state':j['state'],'cancellation_requested':True}
@app.post('/api/inspect',status_code=202)
async def inspect(file:UploadFile=File(...),kind:str=Form(...),confidence:float|None=Form(None),review_threads:bool=Form(False)):
    if confidence is None: confidence=detector.confidence or .25
    if kind not in ['photo','video'] or not .001<=confidence<=1: raise HTTPException(422,'Invalid inspection settings')
    if file.filename and (Path(file.filename).name!=file.filename or '\\' in file.filename or '\x00' in file.filename): raise HTTPException(422,'Upload filenames must not contain filesystem paths')
    if detector.model is None: raise HTTPException(503,detector.error or 'Model missing')
    if not scheduler.reserve(): raise HTTPException(409,'Another inspection is active; stop it or wait')
    job_id=None
    try:
        job_id=create(kind,file.filename or 'Upload',confidence)
        dest=storage.file(job_id,'input'); size=0
        with dest.open('wb') as out:
            while chunk:=await file.read(1024*1024):
                size+=len(chunk)
                if size>MAX_UPLOAD: raise HTTPException(413,'Upload exceeds size limit')
                await asyncio.to_thread(out.write,chunk)
        if not size: raise HTTPException(422,'Empty upload')
        job=record(job_id)
        scheduler.submit(job_id,kind,confidence,review_threads)
        return job
    except (Exception, asyncio.CancelledError) as e:
        interrupted = isinstance(e, asyncio.CancelledError)
        try:
            if job_id:
                try: storage.discard_incomplete(job_id)
                except OSError: log.exception('Could not clean up upload %s',job_id)
                update(job_id,state='aborted' if interrupted else 'failed',
                       error='Inspection upload interrupted' if interrupted else str(e))
        except Exception: log.exception('Failed to finalize upload error for %s',job_id)
        finally: scheduler.gate.release()
        if interrupted or isinstance(e,HTTPException): raise
        raise HTTPException(507,f'Cannot store inspection: {e}')
    finally: await file.close()
@app.get('/api/jobs/{job_id}/files/{kind}')
def download(job_id:str,kind:str,attachment:bool=False):
    j=record(job_id)
    if kind not in ['preview','image','video','json','csv']: raise HTTPException(404,'Unknown artifact')
    if j['state'] not in ['completed','cancelled'] or not j['result']: raise HTTPException(409,'Artifact is not ready')
    if kind=='csv':
        summary=j['summary']
        if not summary: raise HTTPException(404,'No inspection summary is available')
        stream=io.StringIO()
        writer=csv.writer(stream)
        writer.writerow(['Inspection ID','Assessment','Defect category','Count'])
        for name,count in sorted(summary['class_counts'].items()) or [('',0)]:
            writer.writerow([job_id,summary['status'],name,count])
        review = j['result'].get('garment_review') or {}
        for label,count in sorted(Counter(row['label'] for row in review.get('findings', [])).items()):
            writer.writerow([job_id,'review',label,count])
        return Response(stream.getvalue(),media_type='text/csv',headers={'Content-Disposition':f'attachment; filename="{job_id}.csv"'})
    if kind=='preview' and j['kind']!='photo': raise HTTPException(404,'Preview unavailable')
    if kind not in ('json','preview') and kind!=j['result'].get('artifact'): raise HTTPException(404,'Artifact unavailable')
    path=storage.file(job_id,kind)
    if not path.is_file(): raise HTTPException(404,'Artifact missing from storage')
    return FileResponse(path,media_type={'preview':'image/jpeg','image':'image/jpeg','video':'video/mp4','json':'application/json'}[kind],filename=path.name if attachment or kind=='json' else None)
@app.websocket('/api/camera')
async def camera(ws:WebSocket):
    origin=ws.headers.get('origin')
    if origin not in LOCAL_ORIGINS: return await ws.close(code=1008,reason='Untrusted origin')
    await ws.accept()
    try: confidence=float(ws.query_params.get('confidence',str(detector.confidence or .25)))
    except ValueError: return await ws.close(code=1008,reason='Invalid confidence')
    if not .001<=confidence<=1: return await ws.close(code=1008,reason='Invalid confidence')
    if detector.model is None: return await ws.close(code=1013,reason='Model unavailable')
    if not scheduler.reserve(): return await ws.close(code=1013,reason='Another inspection is active')
    job_id=None; receiver=None; ended=False; failed=None; task=None
    pending=asyncio.Queue(maxsize=1); stats={'received':0,'processed':0,'replaced':0}; latest=None; total_ms=0; start=time.perf_counter()
    tracker=DefectTracker()
    jpeg_bytes=None
    async def receive_frames():
        nonlocal ended,failed
        try:
            while True:
                packet=await ws.receive()
                if packet['type']=='websocket.disconnect': break
                if packet.get('text')=='stop': break
                data=packet.get('bytes')
                if not data or len(data)>MAX_CAMERA_BYTES: raise ValueError('Camera frame must be JPEG, <= 4 MiB')
                stats['received']+=1
                if pending.full(): pending.get_nowait(); stats['replaced']+=1
                pending.put_nowait(data)
        except Exception as e: failed=str(e)
        finally: ended=True
    try:
        job_id=create('camera','Browser camera',confidence); update(job_id,state='running')
        import threading
        stop=threading.Event(); scheduler.cancel[job_id]=stop
        await ws.send_json({'type':'ready','job_id':job_id})
        receiver=asyncio.create_task(receive_frames())
        while not ended and not stop.is_set():
            if time.perf_counter()-start>MAX_DURATION: break
            try: data=await asyncio.wait_for(pending.get(),timeout=.2)
            except asyncio.TimeoutError: continue
            with open_media_image(io.BytesIO(data),formats=('JPEG',)) as header:
                if header.format!='JPEG' or header.width>1920 or header.height>1080: raise ValueError('Camera requires JPEG <= 1920×1080 pixels')
            image=cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)
            if image is None or image.shape[0]*image.shape[1]>1920*1080: raise ValueError('Invalid camera image or exceeds 1920×1080')
            task=asyncio.create_task(asyncio.to_thread(detector.predict,image,confidence))
            ann,dets,ms=await asyncio.shield(task); stats['processed']+=1; total_ms+=ms
            tracker.update(dets,time.perf_counter()-start)
            ok,jpeg=cv2.imencode('.jpg',ann)
            if not ok: raise OSError('Camera annotation encoding failed')
            jpeg_bytes=jpeg.tobytes()
            latest={'detections':compact_frame_instances(dets),'inference_ms':ms,'artifact':'image','message':None if dets else EMPTY,'tracking':tracker.summary(detector.confidence,include_tracks=False)}
            try:
                await ws.send_json({'type':'frame',**latest,'counters':stats.copy(),'jpeg':base64.b64encode(jpeg_bytes).decode()})
            except (WebSocketDisconnect,RuntimeError): raise CameraDisconnected()
        if failed: raise ValueError(failed)
    except (WebSocketDisconnect,CameraDisconnected): pass
    except asyncio.CancelledError:
        # ASGI servers also cancel WebSocket scopes on ordinary disconnects.
        if app.state.stopping: failed='Camera interrupted by server shutdown'
    except Exception as e:
        failed=str(e)
        log.exception('Camera inspection %s failed',job_id)
    finally:
        # Starlette cancels a disconnected WebSocket's scope. Shield cleanup so the
        # worker completes before releasing the one global inspection slot.
        with anyio.CancelScope(shield=True):
            if receiver:
                receiver.cancel()
                with contextlib.suppress(asyncio.CancelledError): await receiver
            if task and not task.done():
                try: await asyncio.shield(task)
                except Exception as e: failed=str(e)
            stats['pending_discarded_on_stop']=pending.qsize()
            stats['inflight_discarded_on_stop']=max(0,stats['received']-stats['processed']-stats['replaced']-pending.qsize())
            if job_id:
                try:
                    result={**(latest or {'message':'Camera stopped before a frame was processed.'}),'counters':stats,'average_inference_ms':total_ms/stats['processed'] if stats['processed'] else None,'server_session_ms':(time.perf_counter()-start)*1000,'checkpoint_sha256':detector.checkpoint,'confidence':confidence,'timing':'Server perf_counter for inference/session; client RTT measured separately. Replaced = received frames overwritten before inference; pending_discarded_on_stop = queued frames abandoned at shutdown; inflight_discarded_on_stop = accepted frames whose result was abandoned during stop; no cross-clock subtraction.'}
                    if failed:
                        storage.discard_incomplete(job_id)
                        update(job_id,state='failed',error=failed)
                    else:
                        tracking=tracker.summary(detector.confidence)
                        assessment=summarize(tracking['class_counts'],tracking['qualified_detections'],
                                             review_only=detector.demo)
                        result.update(tracking=tracking,assessment=assessment,model=detector.model_info())
                        if jpeg_bytes: storage.file(job_id,'image').write_bytes(jpeg_bytes)
                        storage.write_json(job_id,result)
                        update(job_id,state='cancelled',result=result,summary=assessment)
                except Exception as e:
                    try: update(job_id,state='failed',error=f'Storage failure: {e}')
                    except Exception: log.exception('Cannot persist camera failure')
            scheduler.release(job_id)
            with contextlib.suppress(Exception): await ws.close(code=1011 if failed else 1000,reason=(failed or 'Camera stopped')[:100])
# Production serves the frontend at the same local origin.
if (ROOT/'frontend/dist').is_dir(): app.mount('/',StaticFiles(directory=ROOT/'frontend/dist',html=True),name='frontend')
