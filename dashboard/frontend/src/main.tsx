import React,{useCallback,useEffect,useRef,useState} from 'react';
import {createRoot} from 'react-dom/client';
import {ScanLine,LayoutDashboard,History,ChartNoAxesCombined,ArrowUpRight,Upload,Camera,Image as ImageIcon,Video,Play,Square,Download,Check,AlertCircle,Loader2,Layers,ArrowRight,HardDrive,ShieldCheck,X,FileSearch} from 'lucide-react';
import {api,artifact,assessmentLabel,type Job,type Overview,type Result,type Status} from './api';
import {Distribution,FrameBrowser,InspectionAssessment} from './inspection-details';
import {Evaluation,type EvaluationData} from './evaluation';
import './style.css';
import './workspace-theme.css';
type Page='Inspect'|'History'|'Overview'|'Evaluation';
const pageLabels:Record<Page,string>={Inspect:'Inspect',History:'Reports',Overview:'Dashboard',Evaluation:'Model performance'};
const EMPTY='No defect detected. No detection does not guarantee defect-free fabric.';
function cameraStartupError(error:unknown){
 if(error instanceof DOMException){
  if(error.name==='AbortError'||error.name==='NotReadableError')return 'Chrome could not start the webcam. Close other apps or tabs using it, then try again.';
  if(error.name==='NotAllowedError')return 'Camera access was denied. Allow camera access for this site in Chrome, then try again.';
  if(error.name==='NotFoundError')return 'Chrome could not find a webcam. Connect or enable your camera, then try again.';
 }
 return error instanceof Error?error.message:String(error);
}
function App(){
 const [page,setPage]=useState<Page>('Inspect'),[mode,setMode]=useState<'photo'|'video'|'camera'>('photo'),[status,setStatus]=useState<Status>(),[error,setError]=useState(''),[confidence,setConfidence]=useState(.25),[file,setFile]=useState<File>(),[preview,setPreview]=useState(''),[job,setJob]=useState<Job>(),[jobs,setJobs]=useState<Job[]>([]),[loading,setLoading]=useState(false),[evalData,setEval]=useState<EvaluationData>(),[overview,setOverview]=useState<Overview>(),[filter,setFilter]=useState('all');
 const [showOriginal,setShowOriginal]=useState(false);
 const [reviewThreads,setReviewThreads]=useState(false);
 const resultVideoRef=useRef<HTMLVideoElement>(null);
 const [cameraOn,setCameraOn]=useState(false),[cameraImage,setCameraImage]=useState(''),[cameraResult,setCameraResult]=useState<Result>(),[cameraStats,setCameraStats]=useState({captured:0,replaced:0,sent:0,rtt:0});
 const [cameraConfidence,setCameraConfidence]=useState<number>();
 const [allowLowerConfidence,setAllowLowerConfidence]=useState(false);
 const validatedConfidence=status?.experimental&&!status.validation_selected
   ?undefined:status?.confidence??evalData?.['frozen-settings']?.confidence;
 const defaultConfidence=validatedConfidence??status?.confidence??(mode==='camera' ? .01 : .25);
 const minimumConfidence=allowLowerConfidence ? .001 : (validatedConfidence??.001);
 const setThreshold=mode==='camera'?setCameraConfidence:setConfidence;
 const threshold=Math.max(minimumConfidence,mode==='camera'?(cameraConfidence??defaultConfidence):confidence);
 const videoRef=useRef<HTMLVideoElement>(null),inputRef=useRef<HTMLInputElement>(null),streamRef=useRef<MediaStream|null>(null),wsRef=useRef<WebSocket|null>(null),timerRef=useRef<number|undefined>(undefined),generation=useRef(0),activeCamera=useRef(false),pending=useRef<Blob|null>(null),inFlight=useRef(false),lastSent=useRef(0),capturing=useRef(false);
 const stopCamera=useCallback(()=>{generation.current++;activeCamera.current=false;if(timerRef.current)clearInterval(timerRef.current);timerRef.current=undefined;pending.current=null;inFlight.current=false;capturing.current=false;streamRef.current?.getTracks().forEach(t=>t.stop());streamRef.current=null;if(videoRef.current)videoRef.current.srcObject=null;const ws=wsRef.current;wsRef.current=null;if(ws?.readyState===WebSocket.OPEN){ws.send('stop');ws.close(1000,'User stopped camera')}else ws?.close();setCameraOn(false)},[]);
 useEffect(()=>{const stop=()=>stopCamera();window.addEventListener('pagehide',stop);return()=>{stop();window.removeEventListener('pagehide',stop)}},[stopCamera]);
 useEffect(()=>{let alive=true;const poll=async()=>{try{const s=await api('/status');if(alive)setStatus(s)}catch(e){if(alive)setError(String(e))}};poll();const timer=setInterval(poll,2500);return()=>{alive=false;clearInterval(timer)}},[]);
 useEffect(()=>{if(!job||!['queued','running'].includes(job.state))return;let alive=true;const timer=setInterval(async()=>{try{const j=await api('/jobs/'+job.id);if(alive)setJob(j)}catch(e){if(alive)setError(String(e))}},750);return()=>{alive=false;clearInterval(timer)}},[job?.id,job?.state]);
 useEffect(()=>{if(!file){setPreview('');return}const url=URL.createObjectURL(file);setPreview(url);return()=>URL.revokeObjectURL(url)},[file]);
 useEffect(()=>{api('/evaluation').then(d=>{setEval(d);if(d['frozen-settings'])setConfidence(d['frozen-settings'].confidence)}).catch(e=>setError(String(e)))},[]);
 useEffect(()=>{if(page==='History'||page==='Overview'){api('/history').then(setJobs).catch(e=>setError(String(e)));api('/overview').then(setOverview).catch(e=>setError(String(e)))}if(page==='Evaluation')api('/evaluation').then(setEval).catch(e=>setError(String(e)))},[page]);
 const navigate=(p:Page)=>{stopCamera();setPage(p);setError('')};
 const chooseMode=(m:typeof mode)=>{stopCamera();setMode(m);setJob(undefined);setFile(undefined);setShowOriginal(false);setCameraImage('');setCameraResult(undefined);setError('')};
 const chooseFile=(f?:File)=>{if(!f)return;if(status&&f.size>status.limits.upload_mb*1024*1024){setError('File exceeds upload size limit');return}setFile(f);setJob(undefined);setShowOriginal(false);setError('')};
 const inspect=async()=>{if(!file)return;setLoading(true);setError('');try{const form=new FormData();form.append('file',file);form.append('kind',mode);form.append('confidence',String(threshold));form.append('review_threads',String(mode==='photo'&&reviewThreads));setJob(await api('/inspect',{method:'POST',body:form}))}catch(e){setError(String(e))}finally{setLoading(false)}};
 const startCamera=async()=>{setError('');setCameraImage('');setCameraResult(undefined);setJob(undefined);setLoading(true);const gen=++generation.current;try{
   if(!navigator.mediaDevices?.getUserMedia)throw new Error('Camera API unavailable; use localhost in a supported browser');
   let stream:MediaStream;
   try{
    stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480}},audio:false});
   }catch(e){
    if(gen!==generation.current)return;
    if(!(e instanceof DOMException)||!['AbortError','NotReadableError','OverconstrainedError'].includes(e.name))throw e;
    // Give the device time to release the failed capture before trying its default format.
    await new Promise(resolve=>window.setTimeout(resolve,300));
    if(gen!==generation.current)return;
    stream=await navigator.mediaDevices.getUserMedia({video:true,audio:false});
   }
   if(gen!==generation.current){stream.getTracks().forEach(t=>t.stop());return}streamRef.current=stream;activeCamera.current=true;setCameraOn(true);setCameraStats({captured:0,replaced:0,sent:0,rtt:0});
   // The preview stays mounted, allowing immediate stream binding.
   if(videoRef.current){videoRef.current.srcObject=stream;await videoRef.current.play()}
   if(gen!==generation.current)return;
   const ws=new WebSocket(`${location.protocol==='https:'?'wss':'ws'}://${location.host}/api/camera?confidence=${threshold}`);wsRef.current=ws;
   const send=(blob:Blob)=>{if(ws.readyState!==WebSocket.OPEN||!activeCamera.current)return;inFlight.current=true;lastSent.current=performance.now();ws.send(blob);setCameraStats(s=>({...s,sent:s.sent+1}))};
   ws.onmessage=e=>{
    if(gen!==generation.current)return;
    const data=JSON.parse(e.data);
    if(data.type==='ready'){
     api<Job>('/jobs/'+data.job_id)
       .then(next=>{if(gen===generation.current)setJob(next)})
       .catch(error=>{if(gen===generation.current)setError(String(error))});
     return;
    }
    if(data.type==='frame'){setCameraImage('data:image/jpeg;base64,'+data.jpeg);setCameraResult(data);setCameraStats(s=>({...s,rtt:performance.now()-lastSent.current}));inFlight.current=false;const latest=pending.current;pending.current=null;if(latest)send(latest)}
   };
   ws.onerror=()=>{if(gen===generation.current&&activeCamera.current)setError('Camera connection failed')};
   ws.onclose=e=>{if(gen!==generation.current)return;const wasActive=activeCamera.current;stopCamera();if(wasActive&&e.code!==1000)setError(e.reason||'Camera session failed')};
   const canvas=document.createElement('canvas');
   timerRef.current=window.setInterval(()=>{const v=videoRef.current;if(!v||v.readyState<2||capturing.current||!activeCamera.current)return;capturing.current=true;canvas.width=640;canvas.height=Math.round(640*v.videoHeight/v.videoWidth);canvas.getContext('2d')!.drawImage(v,0,0,canvas.width,canvas.height);canvas.toBlob(blob=>{capturing.current=false;if(!blob||!activeCamera.current||gen!==generation.current)return;setCameraStats(s=>({...s,captured:s.captured+1}));if(inFlight.current||ws.readyState!==WebSocket.OPEN){if(pending.current)setCameraStats(s=>({...s,replaced:s.replaced+1}));pending.current=blob}else send(blob)},'image/jpeg',.8)},150);
 }catch(e){if(gen===generation.current){stopCamera();setError(cameraStartupError(e))}}finally{setLoading(false)}};
 const running=loading||!!job&&['running','queued'].includes(job.state);
 const result=cameraOn?cameraResult:job?.result;
 const garmentReview=result?.garment_review;
 const detections=result?.detections||result?.frames?.flatMap(f=>f.detections)||[];
 const completed=job&&['completed','cancelled'].includes(job.state)&&job.result;
 const resultThreshold=job?.confidence??threshold;
 const classNames=result?.model?.classes??status?.classes??[];
 const counts=result?.assessment?.class_counts??result?.tracking?.class_counts;
 const detectionTotal=result?.assessment?.defect_count??result?.tracking?.unique_defects??result?.detection_count??detections.length;
 const reviewTotal=garmentReview?.findings.length??0;
 const original=completed&&job.kind==='photo'&&job.summary?artifact(job,'preview'):preview;
 const openJob=async(j:Job)=>{stopCamera();setError('');try{const full=await api('/jobs/'+j.id);setMode(j.kind as typeof mode);setFile(undefined);setJob(full);setShowOriginal(false);setPage('Inspect');setCameraImage('');setCameraResult(undefined)}catch(e){setError(String(e))}};
 return <div className="app">
 <header className="masthead">
   <div className="masthead-inner">
     <a className="brand" href="#" onClick={e=>{e.preventDefault();navigate('Inspect')}}>
       <span className="brand-icon"><ScanLine size={22}/></span>FabricVision
     </a>
     <nav aria-label="Workspace navigation">{([{name:'Inspect',icon:ScanLine},{name:'History',icon:History},{name:'Overview',icon:LayoutDashboard},{name:'Evaluation',icon:ChartNoAxesCombined}] as const).map(n=><button key={n.name} aria-current={page===n.name?'page':undefined} className={page===n.name?'nav active':'nav'} onClick={()=>navigate(n.name)}><n.icon size={17}/><span>{pageLabels[n.name]}</span></button>)}</nav>
     <span className="local-pill"><HardDrive size={15}/> Local workspace</span>
   </div>
 </header>
 <main><div className="page-content">
 <div className={'page-heading '+(page==='Inspect'?'inspection-heading':'')}>
   <div className="heading-copy">
     <h1>{page==='Inspect'?'Fabric inspection':pageLabels[page]}</h1>
     <p>{page==='Inspect'?'Check fabric photos, videos, and live camera frames for surface defects.':page==='History'?'Review saved inspections and their annotated results.':page==='Overview'?'Track inspections and the defects flagged across your workspace.':'Review held-out results and training records.'}</p>
   </div>
   {page==='Inspect'&&status?.model_ready&&<dl className="model-spec">
     <div><dt>Detector</dt><dd>{status.architecture}</dd></div>
     <div><dt>Input</dt><dd>{status.imgsz} px</dd></div>
     <div><dt>Defect classes</dt><dd>{status.classes.length}</dd></div>
   </dl>}
 </div>
 {error&&<div role="alert" className="notice error"><AlertCircle size={18}/><span>{error}</span><button aria-label="Dismiss error" onClick={()=>setError('')}><X size={16}/></button></div>}
 {!status&&<div className="notice"><Loader2 className="spin" size={17}/> Connecting to local inference service…</div>}
 {status?.experimental&&<div className="notice"><AlertCircle size={18}/><span><b>Combined V2 experimental demonstration.</b> Inspection results require manual review. {status.model_ready&&!status.validation_selected&&'The 25% confidence default is provisional. Validation is pending.'}</span></div>}
 {status&&!status.model_ready&&<div className="notice error"><AlertCircle size={18}/><span><b>Model unavailable.</b> {status.model_error}</span></div>}
 {page==='Inspect'&&<>{evalData?.test&&<div className="notice"><AlertCircle size={16}/><span>Held-out mAP50 {(evalData.test.metrics.mAP50*100).toFixed(2)}%. Review flagged defects.{status?.unsupported_classes?.length?` Unsupported: ${status.unsupported_classes.join(', ')}.`:''}</span></div>}<div className="inspection-layout"><section className="panel input-panel"><div className="panel-title"><span>Inspection source</span></div><div className="source-tabs">{([{name:'photo',label:'Photo',icon:ImageIcon},{name:'video',label:'Video',icon:Video},{name:'camera',label:'Camera',icon:Camera}] as const).map(m=><button disabled={running&&!cameraOn} aria-pressed={mode===m.name} className={mode===m.name?'selected':''} key={m.name} onClick={()=>chooseMode(m.name)}><m.icon size={17}/>{m.label}</button>)}</div>
 {mode!=='camera'?<><input ref={inputRef} aria-label={mode==='photo'?'Upload photo':'Upload video'} type="file" accept={mode==='photo'?'image/*':'video/*'} disabled={running} onChange={e=>chooseFile(e.target.files?.[0])}/><button className={'dropzone '+(file?'has-file':'')} disabled={running} onClick={()=>inputRef.current?.click()} onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();if(!running)chooseFile(e.dataTransfer.files[0])}}><span className="upload-symbol">{file?<Check size={24}/>:<Upload size={24}/>}</span><b>{file?file.name:`Drop a ${mode} here`}</b><span>{file?`${(file.size/1024/1024).toFixed(2)} MB · Click to replace`:'or click to browse your files'}</span><small>{mode==='photo'?'JPG, PNG, WEBP and other supported images':`Up to 1080p · ${status?.limits.video_seconds||60}s · Audio omitted`}</small><small>Maximum {status?.limits.upload_mb||100} MB</small></button></>:<div className="camera-intro"><Camera size={32}/><b>A live look at your fabric</b><p>Allow camera access to inspect frames locally. One frame is processed at a time.</p><small>Sessions stop after {status?.limits.video_seconds||60}s.</small></div>}
 <div className="settings"><label htmlFor="confidence">Confidence threshold <b>{(threshold*100).toFixed(1)}%</b></label><input id="confidence" type="range" min={minimumConfidence} max="1" step="0.001" value={threshold} disabled={running||cameraOn} onChange={e=>setThreshold(+e.target.value)}/><div className="range-labels"><span>{validatedConfidence!==undefined&&!allowLowerConfidence?'Validated setting':'More candidates'}</span><span>More selective</span></div>
 {!running&&!cameraOn&&<div className="confidence-actions">
 {validatedConfidence!==undefined&&validatedConfidence>.001&&<button type="button" className="text-button" aria-pressed={allowLowerConfidence} onClick={()=>setAllowLowerConfidence(!allowLowerConfidence)}>{allowLowerConfidence?'Hide lower confidence settings':'Explore lower confidence'}</button>}
 {threshold!==defaultConfidence&&<button type="button" className="text-button" onClick={()=>{setThreshold(defaultConfidence);setAllowLowerConfidence(false)}}>Reset to {(defaultConfidence*100).toFixed(1)}%</button>}
 </div>}
 {validatedConfidence!==undefined&&threshold<validatedConfidence&&<p>Below the validated threshold. Expect more false detections.</p>}
 {cameraOn&&<p>Stop the camera to change the threshold.</p>}
 {mode==='photo'&&status?.garment_review_ready&&<div className="thread-review-setting"><label><input type="checkbox" checked={reviewThreads} disabled={running} onChange={e=>setReviewThreads(e.target.checked)}/> Review loose threads and fraying</label><p>A local vision model checks for fine strands. Allow one to two minutes on CPU.</p></div>}</div>
 {mode==='camera'?<button className="primary" disabled={loading||!status?.model_ready||(!cameraOn&&status?.busy)} onClick={cameraOn?stopCamera:startCamera}>{cameraOn?<Square size={16}/>:<Camera size={17}/>} {cameraOn?'Stop live inspection':'Start live inspection'}<ArrowRight size={16}/></button>:<button className="primary" disabled={!file||running||!status?.model_ready||status?.busy} onClick={inspect}>{running?<Loader2 size={17} className="spin"/>:<ScanLine size={17}/>} {running?'Inspecting…':'Start inspection'}<ArrowRight size={16}/></button>}
 {running&&mode!=='camera'&&job&&<div className="progress-area"><div><span>{job.state==='queued'?'Queued':'Processing'} · {Math.round(job.progress*100)}%</span><button onClick={()=>api('/jobs/'+job.id+'/cancel',{method:'POST'}).catch(e=>setError(String(e)))}><Square size={12}/> Cancel</button></div><progress value={job.progress} max="1"/></div>}
 {status?.busy&&!running&&!cameraOn&&<p className="busy-note">Another inspection is active. Wait for it to finish.</p>}
 <div className="privacy"><ShieldCheck size={14}/> Processed on your device. No cloud uploads.</div></section>
 <section className="panel viewer-panel"><div className="panel-title"><span>Inspection view</span><div className="viewer-actions">{completed&&job.kind==='photo'&&original&&<button type="button" className="text-button" aria-pressed={showOriginal} onClick={()=>setShowOriginal(!showOriginal)}>{showOriginal?'Show annotations':'Show original'}</button>}<span className={'view-status '+(running||cameraOn?'processing':'')}>{cameraOn?'● LIVE':running?'PROCESSING':completed?'RESULT':'READY'}</span></div></div><div className={'viewer '+(!job&&!preview&&!cameraOn?'empty-view':'')}>
 <video ref={videoRef} className={cameraOn&&!cameraImage?'live-preview':'live-preview hidden-preview'} muted autoPlay playsInline aria-label="Live camera preview"/>
 {cameraOn&&cameraImage?<img className="camera-output" src={cameraImage} alt="Live annotated camera frame"/>:completed&&job.result?.artifact==='video'?<video ref={resultVideoRef} className="result-media" key={job.id} src={artifact(job,'video')} controls playsInline preload="metadata" aria-label="Annotated inspection video"/>:completed&&job.result?.artifact==='image'?<img className="result-media" src={showOriginal&&original?original:artifact(job,'image')} alt={showOriginal?'Original fabric photo':'Model annotated inspection'}/>:preview?(mode==='photo'?<img className="result-media" src={preview} alt="Selected fabric"/>:<video className="result-media" src={preview} controls aria-label="Selected video"/>):!cameraOn?<div className="empty-state"><div className="scan-frame" aria-hidden="true"><ScanLine size={54} strokeWidth={1}/></div><h3>Waiting for fabric</h3><p>Choose a photo, video, or camera to begin.</p></div>:null}
 {running&&!cameraOn&&<div className="processing-overlay"><Loader2 className="spin"/> Inspecting fabric…</div>}
 {job?.state==='failed'&&<div className="media-error"><AlertCircle/><b>Inspection failed</b><p>{job.error}</p></div>}
 {job?.state==='aborted'&&<div className="media-error"><AlertCircle/><b>Inspection interrupted</b><p>{job.error}</p></div>}
 </div><div className="viewer-footer"><span><Layers size={15}/>{job?job.name:cameraOn?'Live camera':'No source selected'}</span><span>{job?.result?.model?.input_size??status?.imgsz??'—'} px inference · {status?.device?.toUpperCase()||'—'}</span></div></section></div>
 {(completed||cameraResult||job?.state==='failed'||job?.state==='aborted')&&<section className="panel result-panel"><div className="panel-title"><span><FileSearch size={18}/> Inspection results <span className={'state '+job?.state}>{cameraOn?'live':job?.state}</span></span>{completed&&<div className="downloads"><a href={artifact(job,'json',true)}><Download size={14}/> JSON</a>{job.summary&&<a href={artifact(job,'csv',true)}><Download size={14}/> CSV</a>}{job.result?.artifact&&<a href={artifact(job,job.result.artifact,true)}><Download size={14}/> {job.result.artifact==='video'?'Video':'Image'}</a>}</div>}</div>
 {job?.error?<div className="notice error">{job.error}</div>:<><div className="result-stats"><div><small>{result?.tracking?'ESTIMATED UNIQUE DEFECTS':!detectionTotal&&reviewTotal?'REGIONS FOR REVIEW':'DETECTIONS'}</small><b>{detectionTotal||reviewTotal}</b></div><div><small>{garmentReview?.elapsed_ms?'TOTAL INSPECTION':'INFERENCE / FRAME'}</small><b>{garmentReview?.elapsed_ms&&result?.elapsed_ms?`${(result.elapsed_ms/1000).toFixed(1)} s`:result?.inference_ms?.toFixed(0)??'—'} {!garmentReview?.elapsed_ms&&<em>ms</em>}</b></div><div><small>{mode==='video'?'FRAMES PROCESSED':'DETECTOR THRESHOLD'}</small><b>{result?.frame_count??`${(resultThreshold*100).toFixed(1)}%`}</b></div><div><small>MODEL</small><b className="small-value">{result?.model?.architecture??(job?.checkpoint&&job.checkpoint!==status?.checkpoint_sha256?'Earlier model':status?.architecture??'—')}</b></div></div>
 {validatedConfidence!==undefined&&resultThreshold<validatedConfidence&&<p className="empty-warning">Inspected at {(resultThreshold*100).toFixed(1)}% confidence, below the validated {(validatedConfidence*100).toFixed(1)}% setting. Review low-confidence boxes as candidates.</p>}
 {result?.assessment&&<InspectionAssessment assessment={result.assessment} showGeometry={!!detectionTotal||!reviewTotal}/>}
 {result?.model?.experimental&&!status?.experimental&&<p className="inset-note">Combined V2 experimental result. Review flagged detections manually.</p>}
 {garmentReview?.state==='unavailable'&&<p className="empty-warning">Loose-thread review could not complete. The detector results are available below.</p>}
 {!!garmentReview?.findings.length&&<div className="thread-review-results"><b>Loose-thread review · {garmentReview.findings.length} {garmentReview.findings.length===1?'finding':'findings'}</b><p>{garmentReview.model} marked the amber regions. Inspect them before accepting or rejecting the garment. These findings are unscored.</p><ul>{garmentReview.findings.map((finding,i)=><li key={i}>{finding.label} <span className="mono">[{finding.box.join(', ')}]</span></li>)}</ul></div>}
 {result?.tracking&&<p className="inset-note">{result.tracking.raw_detections} frame detections linked across the observed media.</p>}
 {detectionTotal>0?<div className="detection-grid">{classNames.map((cls,i)=>{const ds=detections.filter(d=>d.class_name===cls);const count=counts?.[cls]??ds.length;return <div className="detection-class" key={cls}><span className={'class-dot c'+i}/><b>{cls}</b><span>{count} {result?.tracking?'tracks':count===1?'box':'boxes'}</span><strong>{ds.length?`${(ds.reduce((max,d)=>Math.max(max,d.confidence),0)*100).toFixed(1)}%`:'—'}</strong></div>})}</div>:!garmentReview?.findings.length&&<p className="empty-warning">{result?.message||EMPTY}</p>}
 {detections.length>0&&<details><summary>Detection coordinates and confidence ({detections.length})</summary><div className="table-wrap"><table><thead><tr><th>Class</th><th>Confidence</th><th>Box [x1, y1, x2, y2] in pixels</th></tr></thead><tbody>{detections.slice(0,200).map((d,i)=><tr key={i}><td>{d.class_name}</td><td>{(d.confidence*100).toFixed(2)}%</td><td className="mono">{d.box.map(n=>n.toFixed(1)).join(', ')}</td></tr>)}</tbody></table></div><small>Showing up to 200 boxes. Full frame-level results are in the JSON download.</small></details>}
 {completed&&job.kind==='video'&&!!result?.frame_count&&<FrameBrowser key={job.id} jobId={job.id} onSeek={seconds=>{if(resultVideoRef.current)resultVideoRef.current.currentTime=seconds}}/>}
 </>}{cameraResult&&<p className="camera-counters">Client: captured {cameraStats.captured} · sent {cameraStats.sent} · pending replaced {cameraStats.replaced} · latest RTT {cameraStats.rtt.toFixed(0)} ms. Server: received {cameraResult.counters?.received} · processed {cameraResult.counters?.processed} · replaced {cameraResult.counters?.replaced}. RTT uses the browser clock; inference uses the server clock.</p>}</section>}
 <div className="bottom-info"><div><span className="info-icon"><Layers size={20}/></span><div><b>Supported defect classes</b><p>{status?.classes.join(', ')??'Loading model classes'}</p></div></div><button onClick={()=>navigate('Evaluation')}>View evaluation <ArrowUpRight size={17}/></button></div></>}
 {page==='History'&&<section className="panel history-panel"><div className="panel-title"><span>Inspection history <span className="count">{jobs.length}</span></span><select aria-label="Filter history" value={filter} onChange={e=>setFilter(e.target.value)}><option value="all">All states</option>{['completed','cancelled','failed','aborted','running','queued'].map(s=><option key={s}>{s}</option>)}</select></div>{jobs.length?<div className="table-wrap"><table><thead><tr><th>Source</th><th>Type</th><th>Created</th><th>Threshold</th><th>Status</th><th>Assessment</th><th/></tr></thead><tbody>{jobs.filter(j=>filter==='all'||j.state===filter).map(j=><tr key={j.id}><td><b>{j.name}</b><small className="mono block">{j.id.slice(0,8)}</small></td><td>{j.kind}</td><td>{new Date(j.created).toLocaleString()}</td><td>{(j.confidence*100).toFixed(1)}%</td><td><span className={'state '+j.state}>{j.state}</span></td><td>{j.summary?assessmentLabel[j.summary.status]:'—'}</td><td><button className="text-button" onClick={()=>openJob(j)}>View result <ArrowUpRight size={14}/></button></td></tr>)}</tbody></table></div>:<div className="blank-panel"><History size={34}/><h3>No inspections yet</h3><p>Your saved photos, videos, and camera sessions will appear here.</p><button className="text-button" onClick={()=>navigate('Inspect')}>Start your first inspection <ArrowRight size={16}/></button></div>}<p className="table-note">Most recent 200 inspections. Results and files persist locally across restarts.</p></section>}
 {page==='Overview'&&<>
   <div className="metric-cards">{[
     {label:'Total inspections',value:overview?.total??'—'},
     {label:'Defective',value:overview?.decisions?.defective??0},
     {label:'Defect-free',value:overview?.decisions?.defect_free??0},
     {label:'Review required',value:overview?.decisions?.review??0},
   ].map(metric=><div className="panel metric-card" key={metric.label}><small>{metric.label}</small><strong>{metric.value}</strong></div>)}</div>
   {!status?.clean_assessment_available&&<p className="inset-note">Automatic defect-free assessment requires stronger clean-fabric validation.</p>}
   <div className="overview-grid">
     <section className="panel"><div className="panel-title">Recent inspections<button className="text-button" onClick={()=>navigate('History')}>View reports <ArrowRight size={15}/></button></div>
       {jobs.length?jobs.slice(0,5).map(item=><button key={item.id} className="recent-row" onClick={()=>openJob(item)}>
         <span><b>{item.name}</b><small>{item.kind} · {new Date(item.created).toLocaleDateString()}</small></span>
         <span className={'state '+item.state}>{item.summary?assessmentLabel[item.summary.status]:item.state}</span>
       </button>):<p className="inset-note">No inspections recorded.</p>}
     </section>
     <section className="panel"><div className="panel-title">Defect distribution</div><Distribution counts={overview?.class_counts??{}}/></section>
   </div>
 </>}
 {page==='Evaluation'&&<Evaluation data={evalData} status={status}/>}
 </div></main></div>
}
createRoot(document.getElementById('root')!).render(<App/>);
