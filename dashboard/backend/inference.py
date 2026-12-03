import hashlib, json, math, os, time
import cv2
import numpy as np
from .provenance import has_training_origin, is_evaluated_snapshot
from .config import MODEL, RECORDS, DEVICE, ROOT, MODEL_DEFECT_CLASSES, BOUNDARY_MODEL, BOUNDARY_RECORDS, BOUNDARY_CLASSES, COMBINED_V2_DEMO
from .geometry import contour_arrays, suppress_duplicates
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'runtime/yolo'))
os.environ.setdefault('YOLO_AUTOINSTALL','false')
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'runtime/matplotlib'))
def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


class Detector:
    """Load a checkpoint with its evaluation settings and annotate source pixels."""

    def __init__(self, *, model_path=MODEL, records=RECORDS, device=DEVICE, boundary=None, boundary_classes=(),
                 demo=False):
        self.model_path=model_path
        self.records=records
        self.device=device
        self.model=None
        self.error=None
        self.checkpoint=None
        self.imgsz=None
        self.names=[]
        self.architecture=None
        self.initialization=None
        self.confidence=None
        self.nms_iou=.45
        self.max_detections=100
        self.clean_cutoff=None
        self.quality_head=None
        self.quality_evidence=None
        self.task='detect'
        self.photo_detail=True
        self.boundary=boundary
        self.boundary_classes=frozenset(boundary_classes)
        self.demo=demo
        self.demo_evidence=None

    @property
    def clean_assessment_available(self):
        return self.clean_cutoff is not None or self.quality_head is not None

    def model_info(self):
        info={'architecture':self.architecture,'input_size':self.imgsz,'classes':self.names,'task':self.task}
        if self.demo:
            info['experimental']=True
            info['validation_selected']=bool(self.demo_evidence and self.demo_evidence[0])
        if self.boundary is not None and self.boundary.checkpoint:
            info['boundary']={**self.boundary.model_info(),'checkpoint_sha256':self.boundary.checkpoint,
                              'classes':sorted(self.boundary_classes)}
        return info

    def _load_combined_v2_demo(self):
        from .combined_v2 import INITIALIZATION, PROVISIONAL_CONFIDENCE, SETTINGS, evaluation_records, load_checkpoint

        self.demo_evidence=None
        model, digest=load_checkpoint(self.records)
        self.demo_evidence=evaluation_records(self.records,digest)
        frozen, _, _=self.demo_evidence
        self.task='detect'
        self.imgsz=SETTINGS['imgsz']
        self.nms_iou=SETTINGS['nms_iou']
        self.max_detections=SETTINGS['max_det']
        self.photo_detail=False
        self.names=[model.names[index] for index in range(len(model.names))]
        self.architecture='YOLOv8s Combined V2'
        self.initialization=INITIALIZATION
        self.confidence=frozen['confidence'] if frozen else PROVISIONAL_CONFIDENCE
        self.checkpoint=digest
        self.model=model

    def load(self):
        """Verify the weights and class order before enabling any inspection mode."""
        self.model=None
        self.checkpoint=None
        self.error=None
        self.names=[]
        self.architecture=None
        self.initialization=None
        self.imgsz=None
        self.confidence=None
        self.clean_cutoff=None
        self.quality_head=None
        self.quality_evidence=None
        try:
            if self.demo:
                self._load_combined_v2_demo()
                return
            if not self.model_path.is_file(): raise FileNotFoundError('Detector checkpoint is missing.')
            lineage=json.loads((self.records/'lineage.json').read_text(encoding='utf-8'))
            if lineage.get('purpose') in {'reviewed-debug-overfit', 'infrastructure-smoke'} or lineage.get('mode') == 'smoke':
                raise ValueError('Diagnostic checkpoints cannot be loaded for inspection')
            if not has_training_origin(lineage):
                raise ValueError('Checkpoint training origin could not be verified')
            digest=file_hash(self.model_path)
            if digest!=lineage['checkpoint_sha256']:
                raise ValueError('Checkpoint does not match its training lineage')
            if lineage.get('schema_version')==2 and lineage.get('status')!='completed' and not is_evaluated_snapshot(lineage):
                raise ValueError('The selected training run is incomplete')
            frozen_path=self.records/'frozen-settings.json'
            test_path=self.records/'test.json'
            frozen=json.loads(frozen_path.read_text()) if frozen_path.is_file() else {}
            test=json.loads(test_path.read_text()) if test_path.is_file() else {}
            evaluation_version=test.get('dataset_version', lineage['dataset_version'])
            if test.get('training_dataset_version', evaluation_version)!=lineage['dataset_version']:
                raise ValueError('Evaluation does not identify the selected training dataset')
            for record in (frozen,test):
                if record and (record.get('checkpoint_sha256')!=digest or record.get('dataset_version')!=evaluation_version):
                    raise ValueError('Evaluation records do not match the selected model and dataset')
            if test.get('frozen_settings_sha256') and test['frozen_settings_sha256']!=file_hash(frozen_path):
                raise ValueError('Frozen settings changed after evaluation')
            if lineage.get('schema_version')==2 and (not frozen or not test):
                raise ValueError('The selected model needs validation and held-out evidence')
            import torch
            torch.set_num_threads(4)
            from ultralytics import YOLO
            if lineage.get('mode') in {'full', 'fixture'}:
                from training.fabrid_release import verify_release
                _, model, _ = verify_release(self.records, require_ready=True, model_path=self.model_path)
            else:
                model=YOLO(str(self.model_path))
            names=lineage.get('class_names',list(model.names.values()))
            if not names or len(set(names))!=len(names) or any(name not in MODEL_DEFECT_CLASSES for name in names):
                raise ValueError('Unsupported class map in model lineage')
            if list(model.names.values())!=names:
                raise ValueError('Checkpoint class map mismatch')
            self.task=lineage.get('task','detect')
            if model.task!=self.task or self.task not in ('detect','segment'):
                raise ValueError('Checkpoint task does not match its training record')
            self.imgsz=int(frozen.get('imgsz',lineage['config']['imgsz']))
            self.names=names
            self.architecture=lineage.get('architecture',self.model_path.stem)
            self.initialization=lineage.get('initialization')
            self.confidence=frozen.get('confidence')
            # Preserve the measured inference path for a presentation release.
            # Older releases still use their existing large-photo fallback.
            self.photo_detail=bool(frozen.get('photo_detail',True))
            self.nms_iou=float(frozen.get('nms_iou', .45))
            self.max_detections=int(frozen.get('max_det', 100))
            evidence=test.get('clean_decision',{})
            acceptance=frozen.get('clean_acceptance',{})
            threshold=frozen.get('clean_decision',{}).get('threshold')
            if (
                threshold is not None and evidence.get('precision') is not None
                and evidence.get('false_clear_rate') is not None
                and evidence['precision'] >= acceptance['min_precision']
                and evidence['false_clear_rate'] <= acceptance['max_false_clear_rate']
                and evidence['correct'] >= acceptance['min_correct_clean']
            ):
                self.clean_cutoff=float(threshold)
            quality_path=self.records/'quality.json'
            if quality_path.is_file():
                quality=json.loads(quality_path.read_text())
                if quality['checkpoint_sha256']==digest:
                    self.quality_evidence={key:value for key,value in quality.items()
                                           if key not in ('weights','bias','feature_mean','feature_scale')}
                    validation=quality.get('clean_validation') or {}
                    measured=quality.get('clean_test') or {}
                    if quality.get('clearance_supported') and all(
                        evidence.get('correct',0)>=20 and evidence.get('precision',0)>=.90
                        and evidence.get('false_clear_rate',1)<=.02 for evidence in (validation,measured)
                    ):
                        cutoff=quality['clean_threshold']
                        self.quality_head={
                            'layers':quality['layers'], 'imgsz':quality['imgsz'],
                            'scale':np.asarray(quality['feature_scale']), 'mean':np.asarray(quality['feature_mean']),
                            'weights':np.asarray(quality['weights']), 'bias':quality['bias'],
                            'logit_cutoff':math.log(cutoff/(1-cutoff)),
                        }
            if self.boundary is not None:
                self.boundary.load()
                if self.boundary.error:
                    raise ValueError(f'Boundary checkpoint failed to load: {self.boundary.error}')
                if (self.boundary.task != 'segment' or not self.boundary_classes
                        or not self.boundary_classes.issubset(set(self.boundary.names) & set(names))):
                    raise ValueError('Boundary checkpoint must supply instance masks for the selected classes')
            self.checkpoint=digest
            self.model=model
        except Exception as e: self.model=None; self.error=str(e)
    def _detail_boxes(self, bgr, options):
        import torch
        from torchvision.ops import batched_nms, box_iou

        height, width = bgr.shape[:2]
        crop_height, crop_width = 3 * height // 4, 3 * width // 4
        bottom, right = height - crop_height, width - crop_width
        origins = [(x, y) for y in (0, bottom // 2, bottom) for x in (0, right // 2, right)]
        crops = [bgr[y:y + crop_height, x:x + crop_width] for x, y in origins]
        results = self.model.predict(crops, **options)

        candidates, crop_indices = [], []
        margin_x, margin_y = crop_width * .02, crop_height * .02
        for index, ((x, y), result) in enumerate(zip(origins, results)):
            boxes = result.boxes.data
            # Discard boxes that may have been truncated by a crop boundary.
            inside = (
                (boxes[:, 0] > margin_x) & (boxes[:, 1] > margin_y)
                & (boxes[:, 2] < crop_width - margin_x) & (boxes[:, 3] < crop_height - margin_y)
            )
            boxes = boxes[inside]
            boxes[:, :4] += boxes.new_tensor([x, y, x, y])
            candidates.append(boxes)
            crop_indices.append(torch.full_like(boxes[:, 5], index))

        boxes = torch.cat(candidates)
        crop_ids = torch.cat(crop_indices)
        # Count the supporting crops for each candidate, including its own.
        agreement = (
            (box_iou(boxes[:, :4], boxes[:, :4]) >= .5)
            & (boxes[:, 5, None] == boxes[None, :, 5])
        )
        support = torch.stack([
            agreement[:, crop_ids == index].any(dim=1)
            for index in range(len(origins))
        ]).sum(dim=0)
        boxes = boxes[support >= 3]
        keep = batched_nms(boxes[:, :4], boxes[:, 4], boxes[:, 5], options['iou'])
        return boxes[keep[:options['max_det']]]

    def _instances(self, bgr, confidence, *, agnostic_nms=False, photo_detail=False, clean_cutoff=None):
        from ultralytics.utils.ops import scale_coords

        scan_floor=min(confidence,clean_cutoff) if clean_cutoff else confidence
        # YOLO letterboxes inputs and maps boxes back to original image pixels.
        # NMS resolves overlapping candidates using the validation-time settings.
        options=dict(conf=scan_floor,iou=self.nms_iou,agnostic_nms=agnostic_nms,imgsz=self.imgsz,device=self.device,max_det=self.max_detections,verbose=False,embed=None)
        if self.demo:
            options['quantize']=32
            # Ultralytics uses a strict > filter. Keep threshold equality consistent with evaluation.
            options['conf']=float(np.nextafter(np.float32(scan_floor),np.float32(-np.inf)))
        output=self.model.predict(bgr,**options)[0]
        boxes=output.boxes.data
        clean=bool(clean_cutoff and not (boxes[:,4]>=clean_cutoff).any())
        indices=(boxes[:,4]>=confidence).nonzero().flatten()
        selected=boxes[indices].tolist()
        masks=output.masks.data[indices].cpu().numpy() if output.masks is not None and len(indices) else None
        if self.task=='detect' and photo_detail and not selected and min(bgr.shape[:2]) >= 2 * self.imgsz:
            selected=self._detail_boxes(bgr,{**options,'conf':confidence}).tolist()
        detections=[]
        for index, (x1,y1,x2,y2,score,cls) in enumerate(selected):
            row={'class_id':int(cls),'class_name':self.names[int(cls)],'confidence':score,'box':[x1,y1,x2,y2]}
            if masks is not None:
                mask=masks[index].astype(np.uint8)
                contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
                polygons=[scale_coords(mask.shape,contour.reshape(-1,2).astype(np.float32),bgr.shape[:2])
                          for contour in contours if len(contour)>=3 and cv2.contourArea(contour)>0]
                if polygons:
                    points=np.concatenate(polygons)
                    row['polygons']=[polygon.round(2).tolist() for polygon in polygons]
                    row['box']=[*points.min(axis=0).tolist(),*points.max(axis=0).tolist()]
            detections.append(row)
        return detections, clean

    def _predict(self,bgr,confidence,*,agnostic_nms=False,photo_detail=False,check_clean=False):
        if self.model is None: raise RuntimeError(self.error or 'Model unavailable')
        started=time.perf_counter()
        detections,clean=self._instances(bgr,confidence,agnostic_nms=agnostic_nms,photo_detail=photo_detail,
                                         clean_cutoff=self.clean_cutoff if check_clean else None)
        if self.task=='segment' or self.photo_detail or agnostic_nms:
            detections=suppress_duplicates(detections)
        if self.boundary is not None:
            candidates,_=self.boundary._instances(bgr,confidence,agnostic_nms=agnostic_nms)
            for row in candidates:
                if row['class_name'] in self.boundary_classes and row.get('polygons'):
                    row['class_id']=self.names.index(row['class_name'])
                    detections.append(row)
            detections=suppress_duplicates(detections)
        if check_clean and not detections and self.quality_head and self.confidence is not None and confidence<=self.confidence:
            head=self.quality_head
            vector=self.model.embed(bgr,embed=head['layers'],imgsz=head['imgsz'],device=self.device,rect=False,verbose=False)[0].cpu().numpy()
            value=((vector-head['mean'])/head['scale'])@head['weights']+head['bias']
            clean=bool(value<head['logit_cutoff'])
        # Plot explicitly to avoid reliance on mutable global model names.
        annotated=bgr.copy()
        colors=[(97,145,255),(112,199,57),(189,111,240),(233,187,53),(210,151,81),(80,204,206)]
        thickness=max(2,round(max(bgr.shape[:2])/600))
        font_scale=max(.45,min(.85,max(bgr.shape[:2])/1600))
        outlines=[contour_arrays(d) for d in detections]
        if any(outlines):
            overlay=annotated.copy()
            for d,polygons in zip(detections,outlines):
                if polygons:
                    cv2.fillPoly(overlay,polygons,colors[d['class_id'] % len(colors)],lineType=cv2.LINE_AA)
            cv2.addWeighted(overlay,.24,annotated,.76,0,dst=annotated)
        for d,polygons in zip(detections,outlines):
            x1,y1,x2,y2=map(int,d['box']); color=colors[d['class_id'] % len(colors)]
            if polygons:
                cv2.polylines(annotated,polygons,True,color,thickness,cv2.LINE_AA)
            else:
                cv2.rectangle(annotated,(x1,y1),(x2,y2),color,thickness)
            text=f"{d['class_name']} {d['confidence']:.1%}"
            font=cv2.FONT_HERSHEY_SIMPLEX
            (text_width,text_height),baseline=cv2.getTextSize(text,font,font_scale,1)
            top=max(0,y1-text_height-baseline-6)
            left=max(0,min(x1,annotated.shape[1]-text_width-7))
            cv2.rectangle(annotated,(left,top),(left+text_width+6,top+text_height+baseline+5),(26,28,30),-1)
            cv2.putText(annotated,text,(left+3,top+text_height+2),font,font_scale,color,1,cv2.LINE_AA)
        return annotated,detections,(time.perf_counter()-started)*1000,clean and not detections

    def predict(self,bgr,confidence,*,agnostic_nms=False,photo_detail=False):
        annotated,detections,elapsed,_=self._predict(bgr,confidence,agnostic_nms=agnostic_nms,photo_detail=photo_detail)
        return annotated,detections,elapsed

    def predict_photo(self,bgr,confidence):
        return self._predict(bgr,confidence,photo_detail=self.photo_detail,check_clean=True)
boundary_detector=Detector(model_path=BOUNDARY_MODEL,records=BOUNDARY_RECORDS) if BOUNDARY_MODEL else None
if COMBINED_V2_DEMO:
    detector=Detector(model_path=COMBINED_V2_DEMO/'best.pt',records=COMBINED_V2_DEMO,demo=True)
else:
    detector=Detector(boundary=boundary_detector,boundary_classes=BOUNDARY_CLASSES)
