# Activation functions, losses and optimization

![SiLU, sigmoid and a two-logit softmax slice](assets/activation-functions.png)

## Activation and output functions

| Function | Formula and derivative | Input → output | Use in Combined V2 |
|---|---|---|---|
| SiLU, also called Swish with β=1 | `f(x)=xσ(x)`; `f′(x)=σ(x)+xσ(x)(1−σ(x))` | ℝ → approximately [−0.2785, ∞) | After BatchNorm in the standard Ultralytics Conv blocks, including the inner Conv blocks of C2f and Detect |
| Sigmoid | `σ(x)=1/(1+exp(−x))`; `σ′(x)=σ(x)(1−σ(x))` | ℝ → (0, 1) | Class logits in the Detect inference output and detached class scores used by task-aligned target assignment |
| Softmax | `pᵢ=exp(zᵢ−m)/Σⱼexp(zⱼ−m)`, with `m=max(z)`; `∂pᵢ/∂zⱼ=pᵢ(δᵢⱼ−pⱼ)` | ℝᴷ → a positive probability simplex, with components summing to 1 | Each of the four 16-bin distance distributions. Training DFL uses the corresponding log-softmax |
| Linear readout | `f(x)=x`; `f′(x)=1` | ℝ → ℝ | The final prediction convolutions emit logits. The fixed DFL projection computes a linear expectation after softmax |

SiLU gates its input with sigmoid. At `x=−1`, the output is about −0.269. At `x=1`, it is about 0.731. Its smooth response and small negative values support gradient flow through most of the input domain. The far-negative tail saturates and the function costs more to compute than a simple rectifier. FiberVision inherits this activation from the checkpoint architecture.

Sigmoid gives independent scores, appropriate for per-class BCE targets. At zero, sigmoid is 0.5 and its derivative is 0.25. At large absolute logits the derivative shrinks. The score ranks candidates but needs separate calibration to be interpreted as a real-world probability of correctness.

Softmax couples scores within one distribution. In the plotted two-logit slice `(x,0)`, the first probability equals sigmoid and the second equals its complement. For two logits `(2,0)`, probabilities are about (0.881, 0.119). In the actual detector the normalization applies separately to 16 bins per side. An expectation provides a continuous distance, but the finite bin support and broad distributions can limit precision. Subtracting the maximum before exponentiation avoids overflow.

## Actual loss

The Ultralytics `v8DetectionLoss` uses task-aligned assignment with class-score and localization signals. Its positive candidates get soft target scores. Let `S=max(1,Σ target scores)`, let `wᵢ` be a foreground candidate's summed target score, and let `B` be batch size.

### Classification

Binary cross entropy with logits uses

`BCE(z,t)=max(z,0)−zt+ln(1+exp(−|z|))`.

Sum over candidate/class pairs and divide by `S`. As an illustration, with sigmoid probability 0.8 and a positive target, BCE is `−ln(0.8)=0.2231`. If the target is 0.6, the same prediction gives `−0.6 ln(0.8)−0.4 ln(0.2)≈0.7777`. Its logit gradient is `σ(z)−t`. No inverse-frequency weighting was enabled.

### Complete IoU regression

`CIoU = IoU − ρ²/c² − αv`, with `v=(4/π²)(atan(w_gt/h_gt)−atan(w_pred/h_pred))²` and `α≈v/(1−IoU+v)` with numerical stabilization. Here `ρ` is center distance and `c` is the diagonal of the smallest enclosing rectangle. The loss is `Σᵢ wᵢ(1−CIoUᵢ)/S`.

For two 4×4 boxes shifted one pixel horizontally, intersection is 12 and union is 20. IoU is 0.60. Their aspect ratios match, so `v=0`. The enclosing box is 5×4, and `CIoU=0.60−1/41≈0.5756`. The unweighted penalty is about 0.4244.

### Distribution Focal Loss

For each foreground edge, a continuous target distance `d` falls between bins `l=floor(d)` and `r=l+1` after clipping into valid range. DFL is `−(r−d)ln(p_l)−(d−l)ln(p_r)`. The source averages over four edges, weights by `wᵢ` and divides by `S`. For distance 3.25 and probabilities `p₃=0.60, p₄=0.30`, the loss is `−0.75ln(0.60)−0.25ln(0.30)≈0.6841`. At inference `Σ k p_k` yields the distance in grid units.

The configured gains are **7.5 CIoU, 0.5 BCE, 1.5 DFL**. The gain-weighted components are summed and the criterion scales the returned optimization loss by batch size. For normalized component values 0.40, 0.25 and 0.70, the weighted sum is 4.175 and its batch-size-four scaled value is 16.7. Example values illustrate arithmetic and are not measured training-loss components.

## Optimization and stopping

Let gradient `gₜ=∂L/∂θₜ`. AdamW updates the exponential moments `mₜ=β₁mₜ₋₁+(1−β₁)gₜ` and `vₜ=β₂vₜ₋₁+(1−β₂)gₜ²`. With bias-corrected moments, a simplified update is `θₜ₊₁=θₜ−η[m̂ₜ/(sqrt(v̂ₜ)+ε)+λθₜ]`. The decay term is decoupled from the gradient moments. For `θ=1, η=0.0003, m̂=0.10, v̂=0.04, λ=0.0005`, and negligible ε, `θ_next≈0.99984985`. The trainer uses distinct decay/no-decay parameter groups.

The run config records AdamW with initial learning rate 0.0003, final factor 0.01, momentum setting 0.937 and weight decay 0.0005. The optimizer uses the momentum setting as AdamW β₁. The nominal batch size 16 and batch 4 imply accumulation of four batches after warmup. Some parameter groups are exempt from weight decay. Warmup is configured for one epoch. The cosine schedule factor before early stopping follows the form `f+(1−f)(1+cos(πe/E))/2` with `f=0.01` and `E=100`. At the scheduled midpoint the LR would be 0.0001515. The run stopped at epoch 35, before the theoretical 0.000003 endpoint. The best epoch was 15 and patience was 20.

**Actual precision mode.** `amp=False` specifies FP32 training in this run. In supplementary theory, automatic mixed precision can use lower precision on eligible operations and higher precision where stability requires it. Loss scaling can reduce half-precision gradient underflow. The demonstrated FP32 model used neither automatic mixed-precision training nor a separate model quantization step.

**Sources** [Combined V2 training configuration](../../FiberVision_Combined_V2_Colab.ipynb) · [Ultralytics release source](https://github.com/ultralytics/ultralytics/tree/v8.4.203/ultralytics) · [Architecture details](FIBERVISION_MODEL_ARCHITECTURE.md).
