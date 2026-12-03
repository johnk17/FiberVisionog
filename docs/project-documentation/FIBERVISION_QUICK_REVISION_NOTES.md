# FiberVision quick revision notes

## Facts worth memorizing

| Topic | Current implementation |
|---|---|
| Aim | Locate and label candidate fabric defects for local manual review |
| Classes | 0 Needle Mark, 1 Hole, 2 Stain, 3 Missing Yarn |
| Data | Combined V2, 3,192 images, split 2,147 / 560 / 485 |
| Sources | FabriD V5, Fabric Anomaly Recognition, BDFD9 v3, TSFabrics |
| Model | COCO-initialized YOLOv8s, 960 input, anchor-free, strides 8 / 16 / 32 |
| Parameters | 23 top-level modules, 11,137,148 total, 11,137,132 trainable during fine-tuning |
| Blocks | Conv + BN + SiLU, C2f, SPPF, upsample/concat, Detect |
| Scores | Sigmoid class scores and softmax across 16 bins per box edge |
| Training | AdamW, LR 0.0003, cosine, batch 4, FP32, Tesla T4, freeze 0 |
| Epochs | 100 maximum, best 15, completed 35, patience 20 |
| Loss | 7.5 CIoU penalty + 0.5 BCE with logits + 1.5 DFL |
| Preprocess | Aspect-preserving letterbox, BGR → RGB, HWC → BCHW, divide by 255 |
| Augmentation | Train-only HSV saturation/value jitter 0.12; class weighting disabled |
| Operating threshold | 0.15 from validation micro F1 28.29%; match IoU 0.50, NMS IoU 0.70 |
| Independent test | Precision 9.22%, recall 9.13%, F1 9.18%, mAP50 4.36%, mAP50–95 1.38% |
| Key limitations | 33/110 clean false positives, 0/128 Missing Yarn matches, misses require manual review |
| Speed | 245.2 ms/image CPU mean, p95 436.2 ms, forward-only mean 237.8 ms |

## Equations

- `SiLU(x)=xσ(x)`; `σ(x)=1/(1+exp(−x))`.
- `Precision=TP/(TP+FP)`, `Recall=TP/(TP+FN)`, `F1=2TP/(2TP+FP+FN)`.
- `IoU=A_intersection/A_union`. `CIoU=IoU−center penalty−aspect penalty`.
- `DFL=−(r−d)ln(p_l)−(d−l)ln(p_r)` for the two neighboring bins.
- Five-minute memory aid: confidence decides which boxes appear, match IoU decides which boxes count, and NMS IoU decides which overlapping candidates get suppressed.

## What to say at the demo

“This is a four-class detector that highlights regions a person can inspect. This Stain example is from validation. Its displayed confidence is a model score. Overall performance comes from the separate 485-image test. At our frozen threshold, test recall was 9.13%, so all results still require human review.”

**Suggested sequence** Upload Stain or Hole, show original and annotations, open Model performance, show test numbers and explain Missing Yarn limits. Use the [setup and evaluation notes](../../FiberVision_Combined_V2_Demo.md) and [viva questions](FIBERVISION_VIVA_QUESTIONS_AND_ANSWERS.md) for follow-up.
