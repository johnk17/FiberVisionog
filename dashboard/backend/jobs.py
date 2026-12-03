import logging, threading, time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import av, cv2
from PIL import Image, ImageOps
from PIL.Image import open as open_media_image
import numpy as np
from .config import EMPTY, MAX_DURATION, MAX_FRAMES, MAX_PIXELS
from .db import update
from .garment_review import annotate as annotate_review, garment_review
from .geometry import compact_frame_instances
from .inference import detector
from .reporting import photo_summary, summarize
from .storage import storage
from .tracking import DefectTracker

log=logging.getLogger(__name__)
class Scheduler:
    def __init__(self): self.gate=threading.Lock(); self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='inspection'); self.cancel={}
    def reserve(self): return self.gate.acquire(blocking=False)
    def release(self,job_id): self.cancel.pop(job_id,None); self.gate.release()
    def submit(self,job_id,kind,confidence,review_threads=False):
        stop=threading.Event(); self.cancel[job_id]=stop
        self.pool.submit(self.run,job_id,kind,confidence,stop,review_threads)
    def run(self,job_id,kind,confidence,stop,review_threads=False):
        start=time.perf_counter(); result=None
        try:
            update(job_id,state='running')
            source=storage.file(job_id,'input')
            if kind=='photo':
                try:
                    with open_media_image(source,formats=('JPEG','PNG','WEBP','BMP','TIFF','GIF','AVIF')) as im:
                        if im.width*im.height>MAX_PIXELS: raise ValueError('Image exceeds pixel limit')
                        # Correct EXIF orientation before both inference and preview so boxes
                        # use the same pixel coordinates the user sees.
                        image=np.array(ImageOps.exif_transpose(im).convert('RGB'))[:,:,::-1].copy()
                except (FileNotFoundError, PermissionError):
                    raise
                except (OSError, Image.DecompressionBombError, ModuleNotFoundError) as error:
                    # Ultralytics may patch Pillow before this module imports it. Its
                    # optional HEIF fallback also runs on an invalid JPEG.
                    if isinstance(error, ModuleNotFoundError) and error.name != 'pi_heif':
                        raise
                    raise ValueError('The upload could not be decoded as a supported photo. Check that the image is complete.') from error
                annotated,detections,ms,clean=detector.predict_photo(image,confidence)
                review = None
                if review_threads and not detector.demo and garment_review.ready and not stop.is_set() and not any(
                    item['class_name']=='ThreadError' and item['confidence'] >= (detector.confidence or confidence)
                    for item in detections
                ):
                    update(job_id,progress=.35)
                    review = garment_review.inspect(image,stop)
                    if stop.is_set():
                        review = None
                    else:
                        clean = clean and review['state']=='completed' and not review['findings']
                        annotate_review(annotated, review['findings'])
                if not cv2.imwrite(str(storage.file(job_id,'image')),annotated): raise OSError('Cannot save annotation')
                if not cv2.imwrite(str(storage.file(job_id,'preview')),image): raise OSError('Cannot save source preview')
                result={'detections':detections,'inference_ms':ms,'width':image.shape[1],'height':image.shape[0],'message':None if detections else EMPTY,'artifact':'image'}
                if review:
                    result['garment_review'] = review
                    if review['findings']:
                        result['message'] = None
                result['assessment']=photo_summary(detections,image.shape[1],image.shape[0],detector.confidence,
                                                   clean,review_only=detector.demo)
            else:
                try: result=self.video(job_id,source,confidence,stop)
                except av.error.InvalidDataError as error:
                    raise ValueError('The upload could not be decoded as a supported video.') from error
            result['elapsed_ms']=(time.perf_counter()-start)*1000; result['checkpoint_sha256']=detector.checkpoint; result['confidence']=confidence
            result['model']=detector.model_info()
            storage.write_json(job_id,result)
            update(job_id,state='cancelled' if stop.is_set() else 'completed',progress=1 if not stop.is_set() else result.get('progress',0),result=result,summary=result.get('assessment'))
        except Exception as e:
            log.exception('Inspection %s failed',job_id)
            try: storage.discard_incomplete(job_id)
            except OSError: log.exception('Could not clean up inspection %s',job_id)
            update(job_id,state='failed',error=str(e))
        finally: self.release(job_id)
    def video(self,job_id,source,confidence,stop):
        frames=[]; total_ms=0; count=0; progress=0; first=None; last=-1
        output=None; stream=None
        tracker=DefectTracker()
        with av.open(str(source)) as inp:
            if not inp.streams.video: raise ValueError('The upload contains no decodable video stream.')
            vin=inp.streams.video[0]
            duration=float(vin.duration*vin.time_base) if vin.duration else (inp.duration/av.time_base if inp.duration else None)
            if duration is None or duration<=0 or duration>MAX_DURATION: raise ValueError(f'Video must have known duration <= {MAX_DURATION}s')
            if vin.width*vin.height>1920*1080: raise ValueError('Video resolution exceeds 1920×1080')
            try:
                output=av.open(str(storage.file(job_id,'video')),'w',format='mp4',options={'movflags':'+faststart'})
                stream=output.add_stream('libx264',rate=vin.average_rate or 25)
                stream.width=vin.width//2*2; stream.height=vin.height//2*2; stream.pix_fmt='yuv420p'; stream.time_base=Fraction(1,90000); stream.codec_context.time_base=Fraction(1,90000); stream.options={'preset':'ultrafast','crf':'23'}
                for frame in inp.decode(vin):
                    if stop.is_set(): break
                    if count>=MAX_FRAMES: raise ValueError('Video exceeds frame limit')
                    if frame.pts is None: raise ValueError('Missing frame timestamp; cannot preserve timing')
                    timestamp=float(frame.pts*frame.time_base)
                    if first is None: first=timestamp
                    t=timestamp-first
                    if t<last: raise ValueError('Non-monotonic video timestamps')
                    if t>MAX_DURATION: raise ValueError('Video exceeds duration limit')
                    last=t
                    image=frame.to_ndarray(format='bgr24'); ann,dets,ms=detector.predict(image,confidence)
                    tracker.update(dets,t)
                    if ann.shape[:2]!=(stream.height,stream.width): ann=cv2.resize(ann,(stream.width,stream.height))
                    out=av.VideoFrame.from_ndarray(ann,format='bgr24'); out.pts=round(t*90000); out.time_base=Fraction(1,90000)
                    for packet in stream.encode(out): output.mux(packet)
                    count+=1; total_ms+=ms; progress=min(.999,t/duration)
                    frames.append({'index':count-1,'source_timestamp_s':timestamp,'output_timestamp_s':t,
                                   'detections':compact_frame_instances(dets),'inference_ms':ms})
                    if count%5==0: update(job_id,progress=progress)
            finally:
                if stream is not None:
                    for packet in stream.encode(): output.mux(packet)
                if output is not None: output.close()
        if not count:
            if stop.is_set(): return {'artifact':None,'frames':[],'frame_count':0,'detection_count':0,'inference_ms':None,'progress':0,'message':'Cancelled before a frame was processed.'}
            raise ValueError('No video frames processed')
        tracking=tracker.summary(detector.confidence)
        assessment=summarize(tracking['class_counts'],tracking['qualified_detections'],review_only=detector.demo)
        return {'artifact':'video','frames':frames,'frame_count':count,'detection_count':tracking['raw_detections'],'tracking':tracking,'assessment':assessment,'inference_ms':total_ms/count,'progress':progress,'message':None if tracking['raw_detections'] else EMPTY,'audio':'omitted','timestamps':'Source PTS retained relative to first frame; MP4 time base 1/90000s'}
scheduler=Scheduler()
