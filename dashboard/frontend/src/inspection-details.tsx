import React,{useEffect,useState} from 'react';
import {api,assessmentLabel,percentage,type Assessment,type VideoFrame} from './api';

export function InspectionAssessment({assessment,showGeometry=true}:{assessment:Assessment;showGeometry?:boolean}){
  return <div className={`assessment-line ${assessment.status}`}>
    <strong>{assessmentLabel[assessment.status]}</strong>
    {showGeometry&&assessment.box_footprint_fraction!==null&&<span>Box footprint {percentage(assessment.box_footprint_fraction,2)} of image</span>}
    {showGeometry&&assessment.segmented_coverage_fraction!==null&&<span>Mask coverage {percentage(assessment.segmented_coverage_fraction,2)} of image{assessment.masked_detections!==undefined&&` · ${assessment.masked_detections}/${assessment.defect_count} detections`}</span>}
    {showGeometry&&assessment.defects_per_megapixel!==null&&<span>{assessment.defects_per_megapixel.toFixed(2)} detections per MP</span>}
    {assessment.grade&&<span>Grade {assessment.grade.name} · {assessment.grade.profile}</span>}
  </div>;
}

export function Distribution({counts}:{counts:Record<string,number>}){
  const rows=Object.entries(counts).sort((a,b)=>b[1]-a[1]);
  const total=rows.reduce((sum,[,count])=>sum+count,0);
  if(!total)return <p className="inset-note">No defects recorded in assessed inspections.</p>;
  return <ul className="distribution">{rows.map(([name,count])=><li key={name}>
    <span>{name}</span><progress value={count} max={total} aria-label={`${name}, ${count} of ${total}`}/><b>{count}</b>
  </li>)}</ul>;
}

export function FrameBrowser({jobId,onSeek}:{jobId:string;onSeek:(seconds:number)=>void}){
  const [offset,setOffset]=useState(0);
  const [page,setPage]=useState<{frames:VideoFrame[];total:number}>();
  const [error,setError]=useState('');
  const size=12;
  useEffect(()=>{
    let active=true;
    api<{frames:VideoFrame[];total:number}>(`/jobs/${jobId}/frames?offset=${offset}&limit=${size}`)
      .then(result=>{if(active){setPage(result);setError('')}})
      .catch(failure=>{if(active)setError(String(failure))});
    return()=>{active=false};
  },[jobId,offset]);
  return <details className="frame-browser"><summary>Frame-level detections</summary>
    {error?<p role="alert">{error}</p>:page?<><div className="table-wrap"><table>
      <thead><tr><th>Frame</th><th>Timestamp</th><th>Detections and tracks</th><th>Inference</th></tr></thead>
      <tbody>{page.frames.map(frame=><tr key={frame.index}>
        <td>{frame.index+1}</td>
        <td><button className="text-button" onClick={()=>onSeek(frame.output_timestamp_s)}>{frame.output_timestamp_s.toFixed(2)} s</button></td>
        <td>{frame.detections.length?frame.detections.slice(0,5).map(d=>`${d.class_name} ${percentage(d.confidence)}${d.track_id?' #'+d.track_id:''}`).join(', '):'No detections'}{frame.detections.length>5&&` · ${frame.detections.length-5} more`}</td>
        <td>{frame.inference_ms.toFixed(0)} ms</td>
      </tr>)}</tbody>
    </table></div><div className="frame-controls">
      <button type="button" className="text-button" disabled={!offset} onClick={()=>setOffset(Math.max(0,offset-size))}>Previous</button>
      <span>{Math.min(offset+1,page.total)}–{Math.min(offset+size,page.total)} of {page.total}</span>
      <button type="button" className="text-button" disabled={offset+size>=page.total} onClick={()=>setOffset(offset+size)}>Next</button>
    </div></>:<p>Loading frame details…</p>}
  </details>;
}
