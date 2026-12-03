# FiberVision complete technical guide

## System in one minute

FiberVision takes a photograph, recorded video or live camera frame and proposes locations and categories for fabric defects. It uses a four-class YOLOv8s detector initialized with COCO weights and fully fine-tuned on 2,147 Combined V2 training images. The local interface shows category, confidence, box and count. It also lets an operator review the original, save results and examine model performance. It requires manual review for all inspections. The independent 485-image test achieved 9.18% F1 at confidence 0.15, so recognizing genuine example defects and detecting defects reliably across unfamiliar fabric are very different outcomes.

**Companion references**

- [Technology stack](FIBERVISION_TECHNOLOGY_STACK.md)
- [Computer vision pipeline](FIBERVISION_COMPUTER_VISION_PIPELINE.md)
- [Model architecture and numbered modules](FIBERVISION_MODEL_ARCHITECTURE.md)
- [Activations, losses and optimization](FIBERVISION_ACTIVATION_AND_LOSS_FUNCTIONS.md)
- [Dataset, samples and evaluation](FIBERVISION_DATASET_AND_EVALUATION.md)
- [90 viva questions and answers](FIBERVISION_VIVA_QUESTIONS_AND_ANSWERS.md)
- [Quick revision notes](FIBERVISION_QUICK_REVISION_NOTES.md)

## 1. Computer vision foundations

An image is a spatial sampling grid. Resolution gives grid size and bit depth specifies how many values each sample can represent. An 8-bit color photo uses values 0–255 in three color channels. A JPEG encodes those samples compactly and the decoder reconstructs a pixel array. RGB is the model channel order. The application usually works in BGR when it draws with OpenCV. A 640×480 RGB image has 307,200 pixels and 921,600 channel values.

An `H×W×3` image array can be transposed to `3×H×W`. Stacking samples gives `N×3×H×W`. The detector uses floating-point values divided by 255. Normalization establishes consistent numerical scale. Resizing changes the sampling grid. Letterboxing pads a uniformly resized image to compatible dimensions and preserves geometric ratios. Anisotropic stretching could change the apparent shape of a hole or the aspect ratio of a yarn fault.

An edge is a local intensity or color change. Texture is a recurring local pattern such as woven ridges. Classical methods use hand-designed filters, for example Sobel gradients for edges. The current detector learns convolutional filters. It has no separate Sobel or handcrafted texture stage. Early receptive fields can respond to small edges and repeated patterns. Larger fields can distinguish a local interruption from the surrounding weave.

Image classification answers which label describes the image. Detection outputs one or more classes and locations. Segmentation assigns pixels to a class or instance. FiberVision represents each detection as a class ID, class name, confidence and source-image `[x₁,y₁,x₂,y₂]` corners. Box area is an approximate footprint.

## 2. CNNs and gradient learning

An artificial neuron computes a weighted sum of inputs plus bias, followed by a nonlinear transform. In a convolution, a small weight array is reused across spatial positions. Applying one filter produces one feature map. At one output position, the response is the sum of elementwise products over the filter’s source patch and channels, plus bias where present. For the patch `[[1,2],[3,4]]` and filter `[[1,0],[0,−1]]`, the response is −3 before bias or activation. Libraries commonly implement cross-correlation under the name convolution.

Stride controls how far the filter moves per step. Padding adds border samples and changes the output size. A spatial axis of length `n` gives `floor((n+2p−d(k−1)−1)/s+1)` with padding `p`, dilation `d`, kernel `k` and stride `s`. A 960 axis with a 3×3 kernel, pad 1 and stride 2 yields 480 positions. A receptive field is the source region that can affect an activation. With accumulated stride `j`, applying a kernel of size `k` increases theoretical receptive field by `(k−1)j` for dilation one.

Max pooling preserves a strong local response and can enlarge context. SPPF applies 5×5 stride-one max pooling repeatedly and concatenates the intermediate activations. Batch normalization transforms features using `γ(x−μ)/sqrt(σ²+ε)+β`, with batch estimates during training and running estimates at inference. Inference fusion can absorb BatchNorm into convolution weights and biases. It changes execution representation while preserving the intended algebra.

Forward propagation combines these operations to produce class and box outputs. The loss compares predictions to assigned targets. Backpropagation applies the chain rule to compute gradients. In simple gradient descent, `θ_new=θ−η∇L`. AdamW adjusts updates using first and second moments and applies decoupled decay. For example a gradient of 0.2, LR 0.01 and ordinary descent would move a parameter from 1.000 to 0.998.

## 3. Current architecture and activation placement

The model has **23 top-level graph modules** and **11,137,148 scalar parameters** before inference fusion. **11,137,132** were eligible for fine-tuning. The fixed DFL projection uses the remaining 16. The checkpoint load verifies model task, class order, weights digest and graph tensor shapes. Its gradients are disabled for inference.

Modules 0–9 form the backbone, with stride-changing Conv layers, C2f blocks and SPPF. C2f splits, processes and concatenates intermediate features. Modules 10–21 form the neck, upsizing deep maps and concatenating them with finer backbone maps, then downsampling refined detail and combining it again. Module 22 consumes modules 15, 18 and 21 at strides 8, 16 and 32. At 960 square these grids are 120², 60² and 30². The exact per-module graph appears in the [architecture reference](FIBERVISION_MODEL_ARCHITECTURE.md).

The decoupled head produces four independent class logits and 64 regression logits at each grid location. Sigmoid turns each class logit into a score. Softmax across each group of 16 box bins supplies a distribution. The expectation over bin indices gives a distance to an edge. Strides convert to pixels and the decoder combines distances with the grid reference point. This is anchor-free because reference points do not carry fixed sizes or aspect ratios.

**Nonlinearities.** Standard Conv blocks use SiLU, `xσ(x)`, after BatchNorm. Its derivative is `σ(x)+xσ(x)(1−σ(x))` and its range includes a small negative region down to about −0.2785. Sigmoid maps real logits into (0,1) with derivative `σ(1−σ)`. Softmax normalizes a vector into probabilities, with derivative `pᵢ(δᵢⱼ−pⱼ)`. Final output convolutions are linear readouts. SiLU supports smooth learned features, sigmoid supplies independent class scores and softmax supplies competing distance-bin probabilities. Saturation may attenuate gradients and scores need calibration before a probabilistic interpretation. [Graphs and worked examples](FIBERVISION_ACTIVATION_AND_LOSS_FUNCTIONS.md)

## 4. Dataset and transfer learning

Combined V2 maps Needle Mark, Hole, Stain and Missing Yarn to IDs 0–3. It uses 2,147 training, 560 validation and 485 independent test images. FabriD V5 provides most training data and all evaluation data. The remaining training sources are Fabric Anomaly Recognition, BDFD9 v3 and TSFabrics. A YOLO label lists normalized center x/y and width/height. Clean labels are empty. Related identified captures stay in their assigned split. Class counts remain unequal, and results can vary with fabric and capture patterns.

Training preserves aspect ratios and applies saturation/value jitter at 0.12 each. Geometric jitter, flipping, mosaic/mix augmentations and multi-scale jitter were disabled. No class reweighting was applied. Such adjustments are theory or future design options unless independently documented for a different experiment. The evidence and per-class counts are in the [dataset reference](FIBERVISION_DATASET_AND_EVALUATION.md).

Transfer learning starts from features learned on another task. COCO-pretrained `yolov8s.pt` supplies compatible tensors. The four-class model adapts the head and initializes tensors whose shapes changed. A frozen backbone would update only later layers. Partial fine-tuning would release selected layers. Here `freeze=0` leaves the backbone, neck and learnable head open to optimization. For example, gradient feedback for a localized stain can adjust filters that originally responded to broad intensity patterns. The fixed DFL projection is deliberately excluded from updates.

## 5. Loss and training settings

The detector uses task-aligned assignment to select candidates that agree in class score and localization. Classification applies BCE with logits to soft targets across class outputs. Box overlap uses weighted `1−CIoU`, which accounts for overlap, center distance and aspect ratio. Distribution Focal Loss interpolates the negative log probabilities of two neighboring bins around each target edge distance. This gives regression feedback before distances collapse to a single expectation.

The gain-weighted component sum is `7.5 L_CIoU + 0.5 L_BCE + 1.5 L_DFL`. The implementation scales the returned optimization loss by batch size. As a numerical example, BCE for `p=0.8` and target 1 is 0.2231. IoU 0.60 for equally shaped boxes with a one-pixel center offset and enclosing diagonal squared 41 yields CIoU≈0.5756. For DFL, target 3.25 gives weights 0.75 and 0.25 for bins 3 and 4. [Full formulas and optimization examples](FIBERVISION_ACTIVATION_AND_LOSS_FUNCTIONS.md)

AdamW ran at initial LR 0.0003 with cosine scheduling, final factor 0.01, warmup 1 epoch and configured weight decay 0.0005. Batch 4 with nominal batch 16 allows four-step accumulation after warmup. The Colab Tesla T4 accelerated FP32 calculations. AMP was disabled. The model ran for 35 epochs of a 100-epoch configuration. The best validation mAP50–95 occurred at epoch 15. Patience 20 stopped the run. Early stopping used validation fitness rather than independent test data.

## 6. Inference and evaluation

Inference letterboxes, converts BGR to RGB, makes a contiguous tensor and divides by 255. The model outputs crowded candidates on three scales. The detector applies its score threshold, uses class-aware NMS at IoU 0.70 and keeps up to 300 predictions. NMS sorts candidates by score and suppresses highly overlapping competitors from the same class. Inverse letterboxing maps the survivors onto the original photo or frame.

IoU is the intersection area divided by union area. If two boxes have areas 16 and 16 with intersection 12, IoU is 12/20=0.60. Precision tracks the fraction of predicted boxes matched correctly. Recall tracks the fraction of annotated boxes matched. Because missed defects can leave flawed fabric unnoticed, recall needs to be weighed alongside the workload created by false alarms. F1 uses both measures. AP summarizes the precision–recall curve as confidence changes. mAP50 averages class AP at a 0.50 matching threshold, while mAP50–95 includes stricter box thresholds. Neither AP metric equals F1 at the deployed confidence.

The application uses 0.15 because it maximized micro F1 on the 560 validation images. The test keeps it fixed and returned 69 TP, 679 FP and 687 FN. Substitution gives precision 69/748, recall 69/756 and F1 138/1504. Mean matched IoU was 70.16%. Missing Yarn had zero correct test matches at the operating point. The matrix uses rows for truth, columns for predicted classes and Background for unmatched cases. Per-class, confusion and latency data are available in the [independent report](FIBERVISION_DATASET_AND_EVALUATION.md).

## 7. Integration from browser to result

React with TypeScript drives camera controls, image preview, file submission and results. Vite builds the frontend. FastAPI on Uvicorn serves it and the API. A photo/video upload returns an ID to poll. WebSocket handles live JPEG frames. Pillow decodes and orients photos. NumPy holds arrays for Ultralytics and OpenCV. OpenCV draws detections and PyAV preserves relative video timestamps in an annotated MP4. SQLAlchemy persists inspection status in SQLite and Alembic maintains its schema. Media artifacts are stored locally.

The detector verifies that the checkpoint and model evaluation records belong together. Every Combined V2 inspection is experimental and reviewed manually. The frontend can show original and annotated images, frame timestamps and coordinates. Offline source, output and confidence can be traced from example to local app. The actual timings include a CPU inference pipeline mean of 245.2 ms/image, distinct from browser round-trip latency.

## 8. Suggested viva demonstration

1. Open the local dashboard and upload the Hole or Stain validation original. Point out the class, box, confidence and coordinate row.
2. Switch to the original to show where localization comes from. State that selected validation examples illustrate capability.
3. Open **Model performance** and show the frozen 0.15 point, the 485-image test and its confusion matrix.
4. Explain 33 clean image alarms in 110 and zero Missing Yarn matches in 128 test annotations. Distinguish high sample confidence from reliable generalization.
5. Close with the intended use of manual inspection support. Explain how new capture groups, thin-defect coverage, and external evaluation could test future improvements.

[Windows setup and source](../../README.md) · [Model verification and live evidence](../../FiberVision_Combined_V2_Demo.md)
