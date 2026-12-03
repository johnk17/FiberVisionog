# FiberVision computer vision pipeline

## Images, features and localization

A pixel stores measurements sampled at one image position. Resolution is the number of samples across width and height. An 8-bit RGB image has red, green and blue values in `[0,255]`. It is a three-dimensional array `H × W × 3`. OpenCV often stores the same information in BGR order. The model uses a channel-first tensor `N × 3 × H × W`, with a batch dimension `N`. A feature map is each output channel of a learned operation. Its entries indicate where a feature such as an edge, spot or local texture may be present. Deeper maps combine context across neighboring positions.

Image classification predicts labels for the whole image. Object detection predicts potentially several class-and-box pairs. Segmentation predicts pixel masks. Combined V2 is a box detector, which supplies the spatial area an operator can inspect. The geometry uses rectangles, so box footprint is an approximate area and can include background fabric.

## Offline data flow

1. The archive links each image to a YOLO label file and to provenance, a capture group and hashes. Related captures from identified groups stay in one partition. The training subset has 32 factory images with unavailable capture identities. Validation and test carry preserved FabriD benchmarks.
2. Each label line is `class cx cy w h`, where the last four values are normalized. Empty label files represent clean examples. Label checks validate class IDs, positive extents and image bounds.
3. The Ultralytics loader scales images and letterboxes model inputs. Image and target coordinates use the same scale and offsets. Input tensors use FP32 pixels rescaled by 255. For training, batch shape targets 960 pixels with `rect=False`.
4. The recorded training applies HSV saturation and value jitter at 0.12 each, with hue 0. Geometric jitter, flips, mosaic, mixup, cutmix, copy-paste and multi-scale jitter are disabled. The custom Albumentations list is empty. `cls_pw=0` disables inverse-frequency loss weights. The dataset remains imbalanced by box count.
5. Full fine-tuning updates learnable weights. Validation ranks epochs and determines the inspection confidence. Independent testing uses the frozen operating configuration.

## Runtime flow

```mermaid
flowchart LR
  A[React photo video or camera] --> B[Local FastAPI]
  B --> C[Decode and orient]
  C --> D[Letterbox RGB float tensor]
  D --> E[YOLOv8s backbone]
  E --> F[Multi-scale neck]
  F --> G[Class and distance head]
  G --> H[Decode filter NMS and rescale]
  H --> I[Annotations and inspection result]
  I --> J[Browser and local inspection records]
```

**Letterboxing.** For a square canvas with target width and height 960, let gain `r=min(960/W,960/H)`. Resize to approximately `(rW,rH)` and pad the unused area. For batch-one inference the predictor can use stride-aligned minimal padding. A 640 × 480 image gives a 960 × 720 resize. A square input pads 120 pixels above and below, while a stride-aligned rectangular input can use a shorter canvas.

**Numerical example.** With a square letterbox, a source box `(160,100,240,160)` becomes `(240,270,360,360)` after scaling by 1.5 and adding 120 to both y coordinates. The inverse operation subtracts padding and divides by 1.5, recovering the source box. Corner coordinates are clipped to image bounds. Pixel value 128 becomes approximately 0.502 after dividing by 255. No ImageNet mean/std adjustment is used in this path.

**Prediction.** The detector uses standard class-aware NMS with IoU 0.70, a maximum of 300 results and a validation-selected confidence floor of 0.15. A photo uses the full-frame path. The app reports the original-frame pixel corners and draws category/confidence on the annotated copy. The lower cutoff allowed by the UI is intended for exploration. Reported operating-point metrics apply to 0.15.

**Photo.** The API accepts multipart media and returns a job ID. Pillow checks decoded size and corrects orientation. The worker writes a source preview and annotated JPEG. Browser controls toggle between the two views. Job results include class ID, class name, confidence, box corners, counts and timings. A zero-box result still enters review.

**Video.** PyAV decodes source frames, retains each relative presentation timestamp and passes BGR frames through the detector. OpenCV renders detections. PyAV writes H.264 MP4 and records frame outputs with timestamps for the browser’s seek table. The job reports frame detections and estimated unique tracks. Counting tracks and counting per-frame predictions answer different questions.

**Camera.** The browser captures frames via `getUserMedia`, draws a captured frame to canvas and sends JPEG bytes over a WebSocket. The server limits queued data and reports captured/received/processed counts. A received frame may be replaced before inference under load. The browser displays annotated frames and reports round-trip time. This time includes transport and is distinct from server inference timing.

**Evidence.** The live verification matched the saved validation boxes for every class demonstration and matched direct YOLO on a video frame and a recorded fabric camera frame. A physical camera probe opened and released the device. [Application verification](../../FiberVision_Combined_V2_Demo.md)
