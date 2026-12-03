"""Observe the pinned native trainer without changing its optimization sequence."""

import hashlib
import json
import math
from pathlib import Path

import torch

AMP_SETTINGS = {"fp32": False, "fp16": True, "bf16": "bf16"}
STARTUP_ATTEMPTS = 8
PROBE_INITIAL_SCALE = 1.0


class NumericalInstability(RuntimeError):
    pass


def precision_setting(precision, *, gpu):
    if precision not in AMP_SETTINGS or (not gpu and precision != "fp32"):
        raise ValueError("Select fp32, fp16 or native CUDA bf16.")
    if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("This GPU does not support native CUDA bfloat16.")
    return AMP_SETTINGS[precision]


def verify_precision(args, scaler, amp):
    if (type(amp) is not bool and amp != "bf16") or type(args.get("amp")) is not type(amp) or args["amp"] != amp:
        raise ValueError("Checkpoint precision differs from the approved precision.")
    if bool(scaler) != (amp is True) or (scaler and not (
        math.isfinite(scaler["scale"]) and scaler["scale"] > 0
    )):
        raise ValueError("Checkpoint scaler differs from the approved precision.")


def tensor_stats(tensor):
    values = tensor.detach().float()
    finite = values.isfinite()
    return {
        "min": float(values.masked_fill(~finite, float("inf")).min()) if bool(finite.any()) else None,
        "max": float(values.masked_fill(~finite, -float("inf")).max()) if bool(finite.any()) else None,
        "nan": int(values.isnan().sum()),
        "inf": int(values.isinf().sum()),
    }


def observe_input(batch):
    fields = [batch[name].detach().cpu().contiguous() for name in ("img", "bboxes", "cls", "batch_idx")]
    images, boxes, classes, indices = fields
    digest = hashlib.sha256()
    for field in fields:
        digest.update(str((tuple(field.shape), str(field.dtype))).encode())
        digest.update(field.numpy().tobytes())
    image_stats = tensor_stats(images)
    valid = (not (image_stats["nan"] or image_stats["inf"]) and image_stats["min"] >= 0
             and image_stats["max"] <= 1 and bool(boxes.isfinite().all())
             and bool(((boxes >= 0) & (boxes <= 1)).all()) and bool((boxes[:, 2:] > 0).all())
             and bool(((classes == classes.floor()) & (classes >= 0) & (classes < 4)).all())
             and bool(((indices == indices.floor()) & (indices >= 0) & (indices < len(images))).all()))
    return {"sha256": digest.hexdigest(), "shape": list(images.shape), "input": image_stats,
            "targets": len(boxes), "targets_valid": valid}


class TrainingHealth:
    """Distinguish a fused optimizer invocation from an advanced native step."""

    def __init__(self, trainer, amp, *, diagnostic=False, initial_scale=None):
        self.trainer = trainer
        self.amp = amp
        self.diagnostic = diagnostic
        self.batch = trainer.args.batch
        self.attempted = self.eligible = self.skipped = self.successful = self.warmup = 0
        self.rows = []
        self.autocast = None
        if bool(trainer.amp) != bool(amp) or trainer.scaler.is_enabled() != (amp is True):
            raise NumericalInstability("Native trainer did not enable the requested precision.")
        if initial_scale is not None:
            if not diagnostic or amp is not True or initial_scale != PROBE_INITIAL_SCALE:
                raise ValueError("Only the bounded FP16 comparison may change the initial scaler state.")
            state = trainer.scaler.state_dict()
            trainer.scaler.load_state_dict({**state, "scale": initial_scale})
        self.initial_scale = trainer.scaler.get_scale() if amp is True else None
        self.native_step = trainer.optimizer_step
        trainer.optimizer_step = self.step

    def check_autocast(self, device_type):
        enabled = torch.is_autocast_enabled(device_type)
        dtype = str(torch.get_autocast_dtype(device_type)) if enabled else None
        expected = "torch.float16" if self.amp is True else "torch.bfloat16" if self.amp == "bf16" else None
        if dtype != expected:
            raise NumericalInstability(f"Native forward autocast was {dtype}, expected {expected}.")
        self.autocast = {"enabled": enabled, "dtype": dtype}

    def step(self):
        trainer = self.trainer
        optimizer = trainer.optimizer
        scaler = trainer.scaler
        scale = scaler.get_scale() if self.amp is True else None
        active = [(parameter, group["lr"]) for group in optimizer.param_groups
                  for parameter in group["params"] if parameter.grad is not None]
        tracked = [parameter for parameter, lr in active if lr > 0]

        def steps():
            counters = [counter for p in tracked
                        if (counter := optimizer.state.get(p, {}).get("step")) is not None]
            if counters and counters[0].is_cuda:
                return int(torch.stack(counters).max())
            return max(map(int, counters), default=0)

        before = steps()
        grads = [parameter.grad.detach() for parameter, _ in active]
        norms = torch.stack(torch._foreach_norm(grads)) if grads else torch.empty(0)
        finite = bool(norms.isfinite().all())
        row = {"attempt": self.attempted + 1, "scale_before": scale, "finite_before_clip": finite,
               "gradient_space": "scaled" if scale is not None else "unscaled",
               "native_losses": loss_values(trainer.loss_items)}
        if self.diagnostic or not finite:
            names = {id(parameter): name for name, parameter in trainer.model.named_parameters()}
            row["gradient_norm"] = float(norms.double().norm()) if finite else None
            row["gradient_tensors"] = len(grads)
            stats = [tensor_stats(gradient) for gradient in grads]
            row["nan"] = sum(item["nan"] for item in stats)
            row["inf"] = sum(item["inf"] for item in stats)
            row["first_affected_parameter"] = next(
                (names[id(p)] for (p, _), item in zip(active, stats) if item["nan"] or item["inf"]), None)
            for key, operation in (("min", min), ("max", max)):
                row[f"gradient_{key}"] = operation(
                    (item[key] for item in stats if item[key] is not None), default=None)
        self.attempted += 1
        self.eligible += bool(tracked)
        if any(isinstance(value, str) for value in row["native_losses"].values()):
            row["outcome"] = "rejected_nonfinite_loss"
            self.rows.append(row)
            raise NumericalInstability("Non-finite native detection loss.")
        if not finite and self.amp is not True:
            row["outcome"] = "rejected_nonfinite"
            self.rows.append(row)
            raise NumericalInstability("Non-finite unscaled gradients before native clipping.")
        self.native_step()
        after_scale = scaler.get_scale() if scale is not None else None
        after = steps()
        overflow = scale is not None and after_scale < scale
        if overflow:
            self.skipped += 1
        elif not tracked:
            self.warmup += 1
        elif after > before:
            self.successful += 1
        row.update(scale_after=after_scale, step_before=before, step_after=after,
                   outcome="skipped" if overflow else "warmup" if not tracked else
                   "advanced" if after > before else "no_advance")
        if self.diagnostic or self.successful <= 1 or overflow:
            self.rows.append(row)
        if not finite and not overflow and row.get("nan", 0) + row.get("inf", 0):
            raise NumericalInstability("Native AMP did not skip non-finite gradients.")
        if self.eligible >= STARTUP_ATTEMPTS and self.successful == 0:
            raise NumericalInstability(f"No eligible AdamW updates in {STARTUP_ATTEMPTS} startup attempts.")

    def report(self):
        return {"amp": self.amp, "autocast": self.autocast, "initial_scale": self.initial_scale,
                "attempted": self.attempted, "eligible": self.eligible, "skipped": self.skipped,
                "successful": self.successful, "warmup": self.warmup, "attempts": self.rows,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.trainer.device)
                if self.trainer.device.type == "cuda" else None,
                "gpu_total_bytes": torch.cuda.get_device_properties(self.trainer.device).total_memory
                if self.trainer.device.type == "cuda" else None}


def loss_values(items):
    values = {name: float(value.detach()) for name, value in (items or {}).items()}
    return {name: value if math.isfinite(value) else str(value) for name, value in values.items()}


def write_report(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
