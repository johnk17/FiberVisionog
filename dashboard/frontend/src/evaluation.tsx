import React from 'react';
import {Download} from 'lucide-react';
import {percentage,type Status} from './api';

type OperatingMetrics = {
  tp:number; fp:number; fn:number; precision:number|null; recall:number|null; f1:number|null;
  mean_matched_iou:number|null; false_negative_rate:number|null;
};
type OperatingPoint = {
  confidence:number; overall:OperatingMetrics;
  per_class:(OperatingMetrics & {class_id:number;class_name:string})[];
  confusion_labels:string[]; confusion_matrix:number[][];
  image_level:{false_positive_rate:number|null;false_negative_rate:number|null;defective_f1:number|null};
  latency_ms:{mean:number;p95:number;mean_forward?:number};
  cohorts:Record<string,{matched:number;instances:number;recall:number|null}>;
};
type MaskMetrics = {class_name?:string;precision:number;recall:number;f1:number;mAP50:number;mAP50_95:number};
type MaskReport = {images?:number;mask_metrics?:MaskMetrics;mask_per_class?:MaskMetrics[];mask_operating_point?:OperatingPoint};
export type EvaluationData = {
  audit?:{counts:Record<string,{accepted:number;clean?:number;verified_empty_labels?:number;instances:Record<string,number>}>};
  lineage?:{schema_version?:number;architecture?:string;initialization?:string;checkpoint_sha256:string;
    config?:{epochs:number;device:string;imgsz:number}};
  validation?:{metrics:{mAP50:number;mAP50_95?:number};images?:number;threshold_sweep?:(OperatingMetrics & {confidence:number})[]};
  test?:{metrics:{mAP50:number;mAP50_95:number;precision:number;recall:number};
    scope?:string; device?:string; hardware?:string; per_class:{class_id:number;class_name:string;mAP50:number;mAP50_95:number;precision:number;recall:number}[];
    operating_point?:OperatingPoint;images?:number}&MaskReport;
  boundary_test?:MaskReport;
  'frozen-settings'?:{confidence:number};
  training_history?:Record<string,string>[];
  comparison?:{selected:string;selection:string;shared_classes:string[];validation_images:number;test_images:number;
    variants:Record<string,{input_size:number;common_images:number;validation_shared:OperatingMetrics;
      test_shared:OperatingPoint;test_native:OperatingPoint;test_shared_ap:{mAP50:number}}>};
  quality?:{architecture:string;clearance_supported:boolean;test:{defective_f1:number;clean_f1:number;
    false_alarm_rate:number;false_clear_rate:number;confusion_matrix:number[][]}};
};

export function Evaluation({data,status}:{data?:EvaluationData;status?:Status}){
  const test=data?.test, operating=test?.operating_point, metrics=operating?.overall;
  const masks=data?.boundary_test??test;
  const testCounts=data?.audit?.counts.test;
  const cleanCount=testCounts?.clean??testCounts?.verified_empty_labels;
  const testCohort=test?.scope?test.images+' held-out subset images':test?.images?`${test.images} held-out images`:'Held-out split';
  const metricsRows=[
    ['mAP50',percentage(test?.metrics.mAP50,2),testCohort],
    ['mAP50–95',percentage(test?.metrics.mAP50_95,2),testCohort],
    ['Precision',percentage(metrics?.precision??test?.metrics.precision,2),testCohort],
    ['Recall',percentage(metrics?.recall??test?.metrics.recall,2),testCohort],
    ['F1',percentage(metrics?.f1,2),testCohort],
    ['Mean matched IoU',percentage(metrics?.mean_matched_iou,2),testCohort],
    ['Clean-image false alarm rate',percentage(operating?.image_level.false_positive_rate,2),
      cleanCount!==undefined?`${cleanCount} verified clean test crops`:'Clean test cohort'],
    ['Defect-image miss rate',percentage(operating?.image_level.false_negative_rate,2),
      test?.images&&cleanCount!==undefined?`${test.images-cleanCount} labeled defective images`:'Defective test cohort'],
  ];
  const maximum=Math.max(1,...(operating?.confusion_matrix.flat()??[]));
  const validation=data?.validation;
  return <>
    {status?.experimental&&!test&&<p className="inset-note">Independent Combined V2 test results are pending.</p>}
    <div className="metric-cards">{metricsRows.map(([label,value,cohort])=><div className="panel metric-card" key={label}>
      <small>{label}</small><strong className={value==='Unmeasured'?'unmeasured':''}>{value}</strong>
      <span>{cohort}</span>
    </div>)}</div>
    {operating&&<p className="inset-note">Precision, recall and F1 use {percentage(operating.confidence)} confidence and at least 50% box overlap. Average precision is measured across thresholds. Batch-one inference pipeline {operating.latency_ms.mean.toFixed(1)} ms mean, {operating.latency_ms.p95.toFixed(1)} ms p95{test?.device?` on ${test.hardware||test.device}`:''}.</p>}
    {operating?.latency_ms.mean_forward!==undefined&&<p className="inset-note">Model forward pass {operating.latency_ms.mean_forward.toFixed(1)} ms mean per image.</p>}
    {validation?.threshold_sweep&&<section className="panel">
      <div className="panel-title">Validation confidence sweep</div>
      <p className="inset-note">{validation.images} validation images. AP50 {percentage(validation.metrics.mAP50,2)} · AP50–95 {percentage(validation.metrics.mAP50_95,2)}. The highest micro F1 selects the operating confidence.</p>
      <div className="table-wrap"><table><thead><tr><th>Confidence</th><th>Precision</th><th>Recall</th><th>F1</th><th>TP</th><th>FP</th><th>FN</th></tr></thead>
        <tbody>{validation.threshold_sweep.map(row=><tr key={row.confidence}>
          <th>{percentage(row.confidence)}{row.confidence===data?.['frozen-settings']?.confidence?' · Selected':''}</th>
          <td>{percentage(row.precision,2)}</td><td>{percentage(row.recall,2)}</td><td>{percentage(row.f1,2)}</td>
          <td>{row.tp}</td><td>{row.fp}</td><td>{row.fn}</td>
        </tr>)}</tbody></table></div>
    </section>}
    {data?.comparison&&<section className="panel">
      <div className="panel-title">Presentation model comparison</div>
      <p className="inset-note">Selected on validation: {data.comparison.selected}. {data.comparison.selection} Shared labels {data.comparison.shared_classes.join(', ')}. The presentation subset contains {data.comparison.validation_images} validation and {data.comparison.test_images} test images.</p>
      <div className="table-wrap"><table>
        <thead><tr><th>Mode</th><th>Input</th><th>Shared validation F1</th><th>Shared test images</th><th>Shared test F1</th><th>Shared test mAP50</th><th>Native test F1</th><th>CPU ms/image</th></tr></thead>
        <tbody>{Object.entries(data.comparison.variants).map(([mode,row])=><tr key={mode}><td>{mode}</td><td>{row.input_size} px</td>
          <td>{percentage(row.validation_shared.f1,2)}</td><td>{row.common_images}</td><td>{percentage(row.test_shared.overall.f1,2)}</td>
          <td>{percentage(row.test_shared_ap.mAP50,2)}</td><td>{percentage(row.test_native.overall.f1,2)}</td>
          <td>{row.test_native.latency_ms.mean.toFixed(1)}</td></tr>)}</tbody>
      </table></div>
    </section>}
    <section className="panel"><div className="panel-title">Per-class test performance</div>
      <div className="table-wrap"><table>
        <thead><tr><th>Defect</th><th>Precision</th><th>Recall</th><th>F1</th><th>AP50</th><th>AP50–95</th><th>Matched IoU</th></tr></thead>
        <tbody>{(test?.per_class??[]).map(row=>{
          const point=operating?.per_class.find(item=>item.class_id===row.class_id);
          return <tr key={row.class_id}><td>{row.class_name}</td>
            <td>{percentage(point?point.precision:row.precision,2)}</td><td>{percentage(point?point.recall:row.recall,2)}</td>
            <td>{percentage(point?.f1,2)}</td><td>{percentage(row.mAP50,2)}</td><td>{percentage(row.mAP50_95,2)}</td>
            <td>{percentage(point?.mean_matched_iou,2)}</td></tr>;
        })}</tbody>
      </table></div>
      {status?.unsupported_classes?.length?<p className="inset-note">Unsupported categories {status.unsupported_classes.join(', ')}. These classes need more reviewed localization examples.</p>:null}
    </section>
    {masks?.mask_metrics&&<section className="panel"><div className="panel-title">Instance mask performance</div>
      <p className="inset-note">{masks.images} held-out images. AP measures contour overlap with annotated masks. {masks.mask_operating_point&&`Precision, recall and F1 use ${percentage(masks.mask_operating_point.confidence)} confidence and 50% mask IoU.`}</p>
      <div className="table-wrap"><table>
        <thead><tr><th>Defect</th><th>Precision</th><th>Recall</th><th>F1</th><th>Mask AP50</th><th>Mask AP50–95</th></tr></thead>
        <tbody>{[masks.mask_metrics,...(masks.mask_per_class??[])].map(row=>{
          const point=row.class_name?masks.mask_operating_point?.per_class.find(value=>value.class_name===row.class_name):masks.mask_operating_point?.overall;
          return <tr key={row.class_name??'overall'}>
            <td>{row.class_name??'Overall'}</td><td>{percentage(point?point.precision:row.precision,2)}</td>
            <td>{percentage(point?point.recall:row.recall,2)}</td><td>{percentage(point?point.f1:row.f1,2)}</td>
            <td>{percentage(row.mAP50,2)}</td><td>{percentage(row.mAP50_95,2)}</td>
          </tr>;
        })}</tbody>
      </table></div>
    </section>}
    <div className="overview-grid">
      <section className="panel"><div className="panel-title">{test?.scope?"Training dataset and sampled evaluation cohorts":"Dataset audit"}</div>
        <div className="table-wrap"><table><thead><tr><th>Split</th><th>Images</th><th>Verified clean</th><th>Defects</th></tr></thead>
          <tbody>{['train','valid','test'].map(split=>{
            const counts=data?.audit?.counts[split];
            return <tr key={split}><td>{split}</td><td>{counts?.accepted??'—'}</td><td>{counts?.clean??counts?.verified_empty_labels??'—'}</td>
              <td>{counts?Object.values(counts.instances).reduce((total,count)=>total+count,0):'—'}</td></tr>;
          })}</tbody>
        </table></div>
        {operating&&<div className="panel-body">{Object.entries(operating.cohorts).map(([key,row])=>
          <p key={key}>{key==='small'?'Small defects':key==='thin'?'Thin defects':key==='low_contrast'?'Low-contrast defects':key} · {row.matched} of {row.instances} matched</p>)}</div>}
      </section>
      <section className="panel"><div className="panel-title">Model and training</div><div className="panel-body lineage">
        <p><span>Architecture</span><b>{status?.architecture??data?.lineage?.architecture??'—'}</b></p>
        <p><span>Initialization</span><b>{data?.lineage?.initialization??'—'}</b></p>
        <p><span>Training epochs</span><b>{data?.training_history?.length??data?.lineage?.config?.epochs??'—'}</b></p>
        <p><span>Input and device</span><b>{status?.imgsz??'—'} px · {status?.device??'—'}</b></p>
        <p><span>Validation mAP50</span><b>{percentage(data?.validation?.metrics.mAP50,2)}</b></p>
        <p><span>Defect-free assessment</span><b>{status?.clean_assessment_available?'Validation and test evidence available':'Insufficient evidence for automatic clearance'}</b></p>
        <p className="mono tiny">{data?.lineage?.checkpoint_sha256}</p>
      </div></section>
    </div>
    {data?.quality&&<section className="panel model-report"><div className="panel-title">Clean and defective classification</div>
      <div className="panel-body">
        <p>{data.quality.architecture}</p>
        <p>Defective F1 {percentage(data.quality.test.defective_f1,2)} · Clean F1 {percentage(data.quality.test.clean_f1,2)}</p>
        <p>Clean-image false alarms {percentage(data.quality.test.false_alarm_rate,2)} · False clears {percentage(data.quality.test.false_clear_rate,2)}</p>
        <p>{data.quality.clearance_supported?'Clearance passed the configured test limits.':'Automatic clearance did not pass the configured test limits.'}</p>
      </div>
    </section>}
    {operating&&<section className="panel model-report">
      <div className="panel-title">Detection confusion matrix
        <a className="text-button" href="/api/model/report" download="FabricVision evaluation.png"><Download size={15}/> Download visual report</a>
      </div>
      <p className="inset-note">Rows are labeled defects and columns are predictions. Background marks unmatched boxes or missed defects.</p>
      <div className="table-wrap"><table className="confusion"><thead><tr><th>Labeled ↘ Predicted →</th>
        {operating.confusion_labels.map(name=><th key={name}>{name}</th>)}</tr></thead>
        <tbody>{operating.confusion_matrix.map((row,index)=><tr key={index}><th>{operating.confusion_labels[index]}</th>
          {row.map((value,column)=><td key={column} style={{backgroundColor:`rgba(102,65,164,${.08+.65*value/maximum})`}}>{value}</td>)}
        </tr>)}</tbody></table></div>
      <details><summary>Training curves and held-out plots</summary><img src="/api/model/report" alt="Training validation curves, held-out AP, precision, recall and confusion matrix"/></details>
    </section>}
  </>;
}
