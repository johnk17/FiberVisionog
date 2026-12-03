"""Observe pretrained transfer and genuine AdamW steps without modifying training."""

import logging
from collections import Counter

import torch

LOG = logging.getLogger(__name__)


def section(name, backbone_count, head_index):
    index = int(name.split(".")[1])
    return "backbone" if index < backbone_count else "neck" if index < head_index else "head"


def architecture(model):
    backbone_count = len(model.yaml["backbone"])
    head_index = len(model.model) - 1
    report = {name: {} for name in ("backbone", "neck", "head")}
    for name, data in report.items():
        modules = [f"{index}:{type(module).__name__}" for index, module in enumerate(model.model)
                   if section(f"model.{index}", backbone_count, head_index) == name]
        parameters = [(key, value) for key, value in model.named_parameters()
                      if section(key, backbone_count, head_index) == name]
        total = sum(value.numel() for _, value in parameters)
        trainable = sum(value.numel() for _, value in parameters if value.requires_grad)
        data.update(modules=modules, parameters=total, trainable=trainable, frozen=total-trainable)
    types = Counter(type(module).__name__ for module in model.modules() if not list(module.children()))
    return dict(modules=len(model.model), leaf_modules=sum(types.values()), leaf_module_types=dict(types),
                classes=model.model[-1].nc, model_stride=model.stride.tolist(), sections=report,
                parameters=sum(item["parameters"] for item in report.values()),
                trainable=sum(item["trainable"] for item in report.values()),
                frozen=sum(item["frozen"] for item in report.values()))


class LearningEvidence:
    def __init__(self, source):
        self.source = source
        self.report = {}
        self.optimizer_evidence = None

    def initialize(self, trainer, restored):
        self.report["architecture"] = architecture(trainer.model)
        if restored:
            self.report["resume"] = {
                "start_epoch_one_based": int(trainer.start_epoch) + 1,
                "optimizer_states": len(trainer.optimizer.state),
                "scheduler_last_epoch": int(trainer.scheduler.last_epoch),
                "learning_rates": [group["lr"] for group in trainer.optimizer.param_groups],
            }
            return
        self.report["source_architecture"] = architecture(self.source)
        source = self.source.state_dict()
        transferred, changed_shape, fresh = [], [], []
        for name, target in trainer.model.state_dict().items():
            if name not in source:
                fresh.append(name)
            elif target.shape != source[name].shape:
                changed_shape.append({"name": name, "source": list(source[name].shape), "target": list(target.shape)})
            elif torch.equal(source[name].to(target), target):
                transferred.append(name)
            else:
                fresh.append(name)
        self.report.update(transferred_tensors=len(transferred), transferred_names=transferred,
                           shape_incompatible_tensors=changed_shape, other_different_tensors=fresh)
        self.optimizer_evidence = OptimizerEvidence(trainer, self.source)

    def check_batch(self, trainer, batch):
        if "batch" in self.report:
            return
        images, boxes, classes = (batch[key] for key in ("img", "bboxes", "cls"))
        if not images.isfinite().all() or images.min() < 0 or images.max() > 1:
            raise RuntimeError("Non-finite or unnormalized image batch.")
        if (not boxes.isfinite().all() or (boxes < 0).any() or (boxes > 1).any()
                or (boxes[:, 2:] <= 0).any() or (classes < 0).any() or (classes >= trainer.data["nc"]).any()):
            raise RuntimeError("Invalid normalized target box or class tensor.")
        self.report["batch"] = {
            "shape": list(images.shape), "dtype": str(images.dtype),
            "range": [float(images.min()), float(images.max())], "boxes": len(boxes),
            "classes": sorted({int(value) for value in classes.flatten().tolist()}),
        }

    def observe_saved_epoch(self, trainer):
        evidence = self.optimizer_evidence.report if self.optimizer_evidence else None
        if not evidence:
            return
        sections = {key: {"updated_pretrained_names": [], "maximum_parameter_change": 0.}
                    for key in ("backbone", "neck", "head")}
        backbone, head = self.optimizer_evidence.backbone, self.optimizer_evidence.head
        for name, report in evidence["updates"].items():
            row = sections[section(name, backbone, head)]
            row["updated_pretrained_names"].append(name)
            row["maximum_parameter_change"] = max(row["maximum_parameter_change"], report["max_delta"])
        self.report["saved_epoch"] = {"epoch_one_based": trainer.epoch + 1, "sections": sections}


def valid_optimizer_evidence(report):
    updates = report.get("updates") or {}
    witnesses = (report.get("resumed_pretrained_witnesses", []) if report.get("resumed")
                 else report.get("transferred_witnesses", []))
    return (
        report.get("method") == "adamw_step_hooks" and report.get("sections") == ["backbone", "neck"]
        and report.get("trainable_optimizer_members", 0) > len(updates)
        and len(updates) == 16 and set(witnesses) == set(updates)
        and all(0 < item[field] < float("inf") for item in updates.values()
                for field in ("learning_rate", "gradient_norm", "max_delta", "optimizer_step"))
    )


class OptimizerEvidence:
    """Observe AdamW via PyTorch hooks. Compare only within an actual optimizer call."""

    def __init__(self, trainer, source, *, resumed=False):
        self.report = None
        self.handles = []
        self.pending = []
        self.updated = {}
        self.steps = 0
        self.finished = False
        self.optimizer = None
        self.resumed = resumed
        self.trainer = trainer
        model = trainer.model
        source_state = source.state_dict()
        self.verified = {}
        self.transfer = []
        self.backbone = len(model.yaml["backbone"])
        self.head = len(model.model) - 1
        self.params = {name: value for name, value in model.named_parameters()
                       if section(name, self.backbone, self.head) != "head"}
        for name, value in self.params.items():
            index = int(name.split(".")[1])
            if (index not in self.verified and value.ndim > 1 and name in source_state
                    and value.shape == source_state[name].shape):
                if torch.equal(value.detach(), source_state[name].to(value)):
                    self.transfer.append(name)
                if resumed or name in self.transfer:
                    self.verified[index] = (name, value)
        expected = {int(name.split(".")[1]) for name, value in self.params.items() if value.ndim > 1}
        if set(self.verified) != expected:
            raise ValueError("Incomplete pretrained backbone/neck witnesses.")
        self.bind(trainer)

    @staticmethod
    def step(optimizer, parameter):
        return int(optimizer.state.get(parameter, {}).get("step", 0))

    def bind(self, trainer):
        if self.finished or self.optimizer is trainer.optimizer:
            return
        for handle in self.handles:
            handle.remove()
        self.optimizer = trainer.optimizer
        groups = {id(p): group for group in self.optimizer.param_groups for p in group["params"]}
        if not self.params or any(not p.requires_grad or id(p) not in groups for p in self.params.values()):
            self.optimizer = None
            raise ValueError("Backbone and neck parameters must all be trainable optimizer members.")
        self.groups = groups
        self.handles = []
        try:
            self.handles.append(self.optimizer.register_step_pre_hook(self.before))
            self.handles.append(self.optimizer.register_step_post_hook(self.after))
        except Exception:
            for handle in self.handles:
                handle.remove()
            self.optimizer = None
            raise

    def before(self, optimizer, _args, _kwargs):
        self.steps += 1
        self.pending.clear()
        try:
            for name, value in self.verified.values():
                lr = float(self.groups[id(value)]["lr"])
                if lr <= 0 or value.grad is None:
                    continue
                norm = float(value.grad.detach().float().norm())
                if 0 < norm < float("inf"):
                    self.pending.append((name, value, value.detach().clone(), lr, norm, self.step(optimizer, value)))
        except Exception as error:
            self.pending.clear()
            LOG.warning("Optimizer evidence could not snapshot gradients: %s", error)

    def after(self, optimizer, _args, _kwargs):
        try:
            for name, value, old, lr, norm, step in self.pending:
                delta = float((value.detach() - old).abs().max())
                if 0 < delta < float("inf") and self.step(optimizer, value) > step:
                    self.updated[name] = {"learning_rate": lr, "gradient_norm": norm, "max_delta": delta,
                                          "optimizer_step": self.step(optimizer, value)}
            if len(self.updated) == len(self.verified):
                self.report = {"method": "adamw_step_hooks", "optimizer_calls": self.steps,
                               "transferred_witnesses": self.transfer, "trainable_optimizer_members": len(self.params),
                               "sections": sorted({section(name, self.backbone, self.head) for name in self.updated}),
                               "updates": self.updated}
                if self.resumed:
                    self.report.update(resumed=True, resumed_pretrained_witnesses=sorted(self.updated))
            if self.report is not None or self.steps >= 32:
                self.finished = True
                for handle in self.handles:
                    handle.remove()
                if self.report is None:
                    LOG.warning("Optimizer evidence remained inconclusive after 32 optimizer calls.")
        except Exception as error:
            LOG.warning("Optimizer update evidence could not be recorded: %s", error)
        finally:
            self.pending.clear()
