# FiberVision model architecture

FiberVision uses the four-class Ultralytics YOLOv8s detection network. Its checkpoint has **23 top-level modules**, **11,137,148 parameters before inference fusion** and **11,137,132 parameters available for fine-tuning**. The difference is the 16-weight fixed DFL projection. All gradients are disabled in the stripped deployed checkpoint. The numel count refers to scalar parameters. A module count refers to graph entries. Individual layer counts depend on how submodules, activation layers and fusion are counted.

The standard 960 × 960 example makes the scale differences easy to see. Actual prediction tensors can have shorter letterboxed dimensions where the predictor can use rectangular padding.

| Index | Input / operation | Channels after block | Spatial size at 960 square | Role |
|---:|---|---:|---:|---|
| 0 | Conv from image, stride 2 | 32 | 480² | Local features |
| 1 | Conv, stride 2 | 64 | 240² | Downsample |
| 2 | C2f, 1 bottleneck | 64 | 240² | Mix and retain features |
| 3 | Conv, stride 2 | 128 | 120² | P3 scale |
| 4 | C2f, 2 bottlenecks | 128 | 120² | P3 skip features |
| 5 | Conv, stride 2 | 256 | 60² | P4 scale |
| 6 | C2f, 2 bottlenecks | 256 | 60² | P4 skip features |
| 7 | Conv, stride 2 | 512 | 30² | P5 scale |
| 8 | C2f, 1 bottleneck | 512 | 30² | Deep context |
| 9 | SPPF, 5×5 max pool reused | 512 | 30² | Connect receptive fields |
| 10 | Upsample module 9 ×2 | 512 | 60² | Top-down fusion |
| 11 | Concat modules 10 and 6 | 768 | 60² | Combine deep and lateral maps |
| 12 | C2f, 1 bottleneck | 256 | 60² | Refine fused P4 |
| 13 | Upsample module 12 ×2 | 256 | 120² | Carry context to P3 |
| 14 | Concat modules 13 and 4 | 384 | 120² | Merge with finer feature map |
| 15 | C2f, 1 bottleneck | 128 | 120² | P3 head input, stride 8 |
| 16 | Conv, stride 2 | 128 | 60² | Bottom-up fusion |
| 17 | Concat modules 16 and 12 | 384 | 60² | Merge detail into P4 |
| 18 | C2f, 1 bottleneck | 256 | 60² | P4 head input, stride 16 |
| 19 | Conv, stride 2 | 256 | 30² | Carry fused maps to P5 |
| 20 | Concat modules 19 and 9 | 768 | 30² | Merge with SPPF context |
| 21 | C2f, 1 bottleneck | 512 | 30² | P5 head input, stride 32 |
| 22 | Detect from 15, 18 and 21 | 68 raw per position | Three scales | Four class logits and four 16-bin distributions |

## Building blocks

- **Conv** applies learned kernels, BatchNorm and SiLU. Stride 2 reduces the grid and increases how many input pixels later activations can depend on.
- **C2f** splits projected features, sends part through bottlenecks, concatenates intermediate features and projects them to the target channels. Backbone bottlenecks in the specified blocks use shortcuts. The neck uses concatenation to preserve information from different resolutions.
- **SPPF** performs sequential 5×5 stride-one max pooling, equivalent in theoretical pooling support to progressively 5×5, 9×9 and 13×13 receptive fields. It concatenates the original and successive pooled maps before projection. Spatial height and width stay constant within the block.
- **Neck** uses nearest-neighbor upsampling for top-down fusion and stride-2 convolutions for bottom-up fusion. Fine maps have better spatial granularity, while coarse maps supply larger-context features.
- **Detect** uses distinct box and class branches. For each grid location, four class logits become independent sigmoid scores. Each of four box sides uses a distribution over 16 distance bins. Softmax and a fixed weighted sum recover edge distances from the grid point. Decoding uses strides to recover image units. Grid reference points do not impose fixed anchor-box sizes or aspect ratios.

## Output shape and verification

At the square example size, the feature grids produce `120² + 60² + 30² = 18,900` locations before filtering. Each location emits `4 + 4×16 = 68` raw values. The regression logits become a box, while the class branch yields four scores. Ultralytics filters by confidence and NMS and converts final coordinates to the source frame.

The checkpoint loader checks the SHA-256, the four indexed names and the detection task. It compares the top-level types and parameter tensor shapes to a four-class YOLOv8s reference. The trainer uses `freeze=0` and always freezes `.dfl`. The import verifies embedded best-epoch evidence. [Checkpoint loader](../../dashboard/backend/combined_v2.py) · [Colab notebook](../../FiberVision_Combined_V2_Colab.ipynb)
