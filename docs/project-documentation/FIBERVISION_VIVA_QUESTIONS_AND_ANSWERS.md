# FiberVision viva questions and answers

## Digital imaging and preprocessing

1. **What does FiberVision do?** It identifies candidate locations and categories of surface defects in photos, uploaded videos and live camera frames.
2. **What is a pixel?** A pixel is a sampled point of an image grid. A color pixel usually has three channel values.
3. **What is resolution?** The number of sampled positions across width and height. A 640×480 image has 307,200 pixels.
4. **What is RGB?** Red, green and blue color channels. The model receives this order. OpenCV media processing conventionally uses BGR.
5. **What is an image tensor?** A numerical array with explicit dimensions. The predictor stacks channel-first images into `N×3×H×W`.
6. **Why divide by 255?** To scale 8-bit pixels to [0,1]. For example, 128 becomes approximately 0.502.
7. **How does resizing differ from letterboxing?** Resizing changes sampled dimensions. Letterboxing uses uniform resizing followed by padding to meet the model’s geometry requirements.
8. **Why preserve the aspect ratio?** Stretching can change the shape of a hole or the width of a yarn fault that the model uses as a cue.
9. **Does 960 mean every inference tensor is square?** The requested inference image size is 960. Batch-one prediction can use shorter stride-aligned padding for a rectangular tensor.
10. **How are boxes mapped back?** Remove the pad, divide by the resize gain, and clip to original image dimensions.
11. **What is augmentation?** It varies training inputs under controlled transformations. The run uses HSV saturation/value jitter and keeps geometry jitter disabled.
12. **Why correct EXIF orientation before prediction?** The original preview and the predicted coordinates then use the same orientation.
13. **What is the difference among classification, detection and segmentation?** Classification labels an image, detection supplies boxes and classes, and segmentation identifies exact pixel regions.
14. **What is an edge or texture feature?** An edge is a local intensity transition. Texture describes recurring local spatial patterns. The model learns filters that can respond to both.

## CNNs and architecture

15. **What is an artificial neuron?** It combines inputs using weights and optional bias, then applies a nonlinear function.
16. **What is a kernel?** The small array of coefficients shared across positions in convolution.
17. **What is a feature map?** A spatial array of responses from a feature channel. Its values show how strongly that channel responds at different positions.
18. **What is convolution in a CNN?** It computes a weighted sum over a local patch and slides that operation across the input. PyTorch conventionally uses cross-correlation for convolution layers.
19. **Why do weights get shared?** A similar local feature may appear anywhere in the image. Sharing also reduces the parameter count.
20. **What is stride?** The number of positions a kernel moves per step. A stride-two convolution approximately halves spatial resolution.
21. **Why is padding used?** It controls output dimensions and gives the border defined context. Model input letterbox padding and a Conv layer’s border padding occur at different stages.
22. **What is a receptive field?** The region of the original input that can affect a selected activation. Stacking layers or pooling can enlarge it.
23. **What is BatchNorm?** Normalization using means and variances followed by learned scale and offset. At inference the network uses running statistics or fused equivalent weights.
24. **What is max pooling?** It retains the maximum value within a local region. In SPPF, repeated pooling enlarges context while keeping spatial dimensions.
25. **What architecture was used?** The Ultralytics YOLOv8s small variant with a four-class, anchor-free Detect head.
26. **How many top-level modules?** Twenty-three, indexed 0 to 22. This counts graph entries, each of which can contain several internal layers.
27. **How many parameters and trainable parameters?** 11,137,148 original parameters and 11,137,132 trainable during fine-tuning. The fixed DFL projection accounts for 16.
28. **Why does the deployed checkpoint have zero gradient-enabled parameters?** Its saved inference form disables gradients. That property differs from the trainability of its layers during fine-tuning.
29. **What does C2f do?** It splits projected features, sends part through bottlenecks, combines intermediate features and projects the result.
30. **What does SPPF do?** It uses repeated 5×5 stride-one max pooling and concatenates context at multiple receptive field sizes.
31. **What are backbone, neck and head?** The backbone extracts features, the neck fuses feature resolutions and the head emits class and box outputs.
32. **Which scales feed Detect?** Modules 15, 18 and 21 with strides 8, 16 and 32. At 960 square their grids are 120×120, 60×60 and 30×30.
33. **How many square-input locations does the head evaluate?** 14,400 + 3,600 + 900 = 18,900 before filtering.
34. **Why are multiple scales useful?** Fine maps give small defects more spatial detail. Coarse maps give wider context for larger regions and patterned fabric.
35. **What does anchor-free mean here?** The model predicts four distances from reference grid points without being assigned pre-sized box templates.
36. **What does the head emit at each grid location?** Four class logits and 64 box logits, grouped into four sets of 16 bins.

## Activations, losses and fine-tuning

37. **What activation is used inside standard Conv blocks?** SiLU after BatchNorm. The formula is `xσ(x)`.
38. **What is the derivative of SiLU?** `σ(x)+xσ(x)(1−σ(x))`. It is 0.5 at zero.
39. **Why use SiLU?** It is the smooth inherited nonlinearity of YOLOv8s. It retains small negative values and supports gradients across most inputs.
40. **What is a disadvantage of SiLU?** It requires sigmoid arithmetic and can have very small responses and gradients for strongly negative inputs.
41. **What is sigmoid and its derivative?** `σ(x)=1/(1+e^(−x))`. The derivative is `σ(x)(1−σ(x))`. Output is between zero and one.
42. **Why use sigmoid for class outputs?** The score for each class can vary independently. The training criterion uses binary cross entropy with logits.
43. **Where is softmax used?** Across the 16 distance bins for each edge of a predicted box. It normalizes the bins, then DFL projection computes their expected value.
44. **What is the softmax derivative?** For outputs `pᵢ` and logits `zⱼ`, `∂pᵢ/∂zⱼ=pᵢ(δᵢⱼ−pⱼ)`. Increasing one logit changes other components.
45. **What does an uncalibrated confidence represent?** A model score useful for ranking candidates. It need not equal the empirical chance that a box is correctly localized.
46. **What is the classification loss?** BCE with logits on task-aligned soft class targets. For a positive target and predicted probability 0.8, BCE is about 0.223.
47. **What is task-aligned assignment?** It selects target/candidate positives based on alignment between class score and location, then supplies soft targets.
48. **What is the box overlap loss?** For weighted foreground candidates it uses `1−CIoU`. CIoU considers IoU, the normalized center distance and an aspect ratio term.
49. **What does Distribution Focal Loss do?** It supervises a discrete distribution around each continuous target edge distance.
50. **How is a target distance of 3.25 supervised?** With 0.75 weight on bin 3 and 0.25 on bin 4. The DFL term is weighted negative log probability.
51. **How are the losses combined?** The configured gains are 7.5 for CIoU, 0.5 for BCE and 1.5 for DFL. The optimization loss is also scaled by batch size.
52. **What is forward propagation?** Running inputs through successive layers to get outputs and a loss.
53. **What is backpropagation?** Applying the chain rule from the loss to compute parameter gradients.
54. **What is full fine-tuning?** Updating learnable backbone, neck and head parameters on the target task. FiberVision uses `freeze=0`, with the fixed DFL projection excluded.
55. **How do frozen, partial and full approaches differ?** Frozen feature extraction trains a replacement head. Partial fine-tuning opens selected blocks. Full fine-tuning updates all learnable blocks.
56. **Which pretrained weights were used?** The official COCO-initialized `yolov8s.pt`. Matching tensors transfer and incompatible output tensors initialize for the four-class head.
57. **What is AdamW?** An optimizer that uses moving first and second gradient moments and applies weight decay separately from those moments.
58. **What learning rate and schedule were used?** Initial LR 0.0003, cosine schedule with 0.01 final factor and configured one-epoch warmup.
59. **What were the batch and accumulation settings?** Actual batch was 4 and nominal batch was 16, implying four batches of accumulation after warmup.
60. **What GPU and precision were used?** An NVIDIA Tesla T4 on Google Colab with CUDA and FP32 training. AMP was disabled.
61. **What is mixed precision?** A training technique that permits lower precision where appropriate and retains higher precision where needed. This project’s specified Combined V2 run used FP32.
62. **How did early stopping work?** Validation fitness peaked at epoch 15. With patience 20 the completed run stopped at epoch 35, within the 100-epoch limit.

## Dataset and measured performance

63. **What data sources were used?** FabriD V5, Fabric Anomaly Recognition, BDFD9 v3 and TSFabrics. Combined V2’s validation and test are from FabriD V5.
64. **How many images were used?** 2,147 for training, 560 for validation and 485 for independent testing, totaling 3,192.
65. **What is the exact class mapping?** 0 Needle Mark, 1 Hole, 2 Stain and 3 Missing Yarn.
66. **What is in each annotation line?** Class ID and normalized x-center, y-center, width and height. A clean image has an empty annotations file.
67. **How was imbalance handled?** The curated dataset retained class-count differences. The run used `cls_pw=0` and did not apply inverse-frequency class weighting.
68. **How did the project reduce leakage?** It preserved official evaluation partition assignments and checked known capture groups and duplicates. Unknown factory capture IDs remain a limitation.
69. **What is IoU?** Intersection area divided by union area. For boxes of area 16 each and intersection 12, IoU is 0.60.
70. **What is NMS?** It suppresses duplicate high-overlap candidates after confidence filtering. FiberVision uses class-aware NMS with IoU 0.70.
71. **Why are the NMS and match IoUs different?** NMS compares predictions to predictions to remove duplicates. Evaluation compares predictions to annotations at IoU 0.50 for the operating-point scores.
72. **What are precision, recall and F1?** Precision is `TP/(TP+FP)`, recall is `TP/(TP+FN)`, and F1 is their harmonic mean.
73. **Why select confidence 0.15?** It maximized micro F1 at 28.29% on validation across the seven tried thresholds. The independent split was evaluated after locking it.
74. **What is AP vs mAP?** AP summarizes the confidence-ranked precision–recall curve for one class and IoU rule. mAP averages it over classes and, for mAP50–95, over multiple IoU levels.
75. **What were the independent results?** Precision 9.22%, recall 9.13%, F1 9.18%, mAP50 4.36% and mAP50–95 1.38%.
76. **How should the confusion matrix be read?** Ground truth is on rows, predictions on columns. Off-diagonal class cells are spatially matched misclassifications. Background records unmatched items.
77. **What was the clean-image false-positive rate?** 33 of 110, or 30%. The denominator is clean images, independent of the number of boxes in each.
78. **What does Missing Yarn performance imply?** There were 2 validation matches and zero independent matches at 0.15. Example detection does not establish reliable Missing Yarn inspection.
79. **How fast was inference?** Mean batch-one CPU pipeline 245.2 ms, p95 436.2 ms, with mean forward pass 237.8 ms. Browser and disk work are measured separately.
80. **Why is recall important to an inspector?** Low recall leaves many defective locations unflagged. Here 687 of 756 labeled test boxes were missed or incorrectly classified.

## Application, frameworks and demonstration

81. **How do the frontend and backend communicate?** The React/TypeScript UI uploads files over HTTP multipart and polls jobs. It sends live JPEGs over WebSocket.
82. **What does Vite do?** It builds frontend assets and supplies a development server/proxy. The verified app serves the built assets from FastAPI through Uvicorn.
83. **What do Pillow, OpenCV and NumPy do?** Pillow decodes and orients photos, OpenCV draws annotations and processes camera JPEGs, and NumPy represents pixels, boxes and evaluation arrays.
84. **How does video preserve timing?** PyAV reads source timestamps and writes the output relative to the first frame. The UI uses frame results to seek in the annotated MP4.
85. **What do SQLite, SQLAlchemy and Alembic do?** SQLite stores local metadata, SQLAlchemy maps objects and transaction operations, and Alembic migrates schemas.
86. **Why use PyTorch and Ultralytics?** PyTorch supplies learned tensor operations and gradient computation. Ultralytics implements the architecture, preprocessing, train/eval loops and detection post-processing.
87. **How is the checkpoint verified?** The importer checks its digest, task, class mapping, model graph and training metadata. The dashboard compares linked evaluation records before reporting the operating point.
88. **What should you say after a zero-box result?** The model supplied no candidate at that confidence and the operator should review the fabric. Zero detections do not establish that it is defect-free.
89. **How was camera functionality checked?** The browser processed recorded fabric frames through its camera path, and a separate physical device probe opened and released the webcam.
90. **What is the next research priority?** Collect diverse real captures, improve coverage of thin defects and hard negatives, then re-evaluate on a fresh independent cohort under a fixed protocol.

[Complete technical guide](FIBERVISION_COMPLETE_TECHNICAL_GUIDE.md) · [Quick revision notes](FIBERVISION_QUICK_REVISION_NOTES.md)
