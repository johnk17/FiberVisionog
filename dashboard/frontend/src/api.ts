export type Detection = {class_id:number; class_name:string; confidence:number; box:number[]; polygons?:number[][][]; track_id?:number};
export type Assessment = {
  status:'defective'|'defect_free'|'review';
  defect_count:number;
  class_counts:Record<string,number>;
  box_footprint_fraction:number|null;
  segmented_coverage_fraction:number|null;
  masked_detections?:number;
  defects_per_megapixel:number|null;
  grade?:{name:string;profile:string}|null;
};
export type Tracking = {unique_defects:number; raw_detections:number; class_counts:Record<string,number>; count_method:string};
export type VideoFrame = {index:number; output_timestamp_s:number; detections:Detection[]; inference_ms:number};
export type GarmentReview = {
  state:'completed'|'unavailable'; model:string; elapsed_ms?:number;
  findings:{label:'Loose thread'|'Frayed edge';box:number[]}[];
};
export type Result = {
  artifact?:string; detections?:Detection[]; frames?:VideoFrame[]; inference_ms?:number;
  elapsed_ms?:number; frame_count?:number; detection_count?:number; message?:string;
  model?:{architecture:string;input_size:number;classes:string[];experimental?:boolean};
  assessment?:Assessment; tracking?:Tracking;
  garment_review?:GarmentReview;
  counters?:{received:number;processed:number;replaced:number};
};
export type Job = {
  id:string; name:string; state:string; kind:string; created:string; confidence:number;
  progress:number; error?:string; result?:Result; checkpoint?:string; summary?:Assessment;
};
export type Status = {
  model_ready:boolean; model_error?:string; checkpoint_sha256?:string; busy:boolean; device:string;
  experimental?:boolean; validation_selected?:boolean;
  imgsz:number|null; classes:string[]; unsupported_classes:string[]; architecture:string|null;
  initialization:string|null; clean_assessment_available:boolean; garment_review_ready:boolean; confidence:number|null;
  limits:{upload_mb:number;video_seconds:number};
};
export type Overview = {total:number; decisions:Record<string,number>; class_counts:Record<string,number>};

export async function api<T=any>(path:string,options?:RequestInit):Promise<T>{
  const response=await fetch('/api'+path,options);
  let data;
  try{data=await response.json()}catch{throw new Error(`Server returned ${response.status}`)}
  if(!response.ok)throw new Error(data.detail||`Request failed (${response.status})`);
  return data as T;
}

export function artifact(job:Job,kind:string,download=false){
  return `/api/jobs/${job.id}/files/${kind}${download?'?attachment=true':''}`;
}

export const assessmentLabel={
  defective:'Defects flagged',
  defect_free:'Defect-free assessment',
  review:'Review required',
};

export function percentage(fraction:number|null|undefined,digits=1){
  return fraction==null?'Unmeasured':`${(fraction*100).toFixed(digits)}%`;
}
