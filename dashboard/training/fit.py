"""Train detection or instance segmentation from random initialization by default."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
from pathlib import Path

import yaml

from .acquire import sha256
from backend.provenance import has_scratch_origin

PROJECT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT / "runtime/yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / "runtime/matplotlib"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("WANDB_MODE", "disabled")


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


class PhotometricVariation:
    """Mild exposure changes and sensor noise without moving annotations."""

    def __call__(self, labels):
        import numpy as np

        if np.random.random() < .2:
            image = labels["img"].astype(np.float32)
            gain = np.random.uniform(.9, 1.1)
            offset = np.random.uniform(-10, 10)
            noise = np.random.normal(0, np.random.uniform(.5, 2.5), image.shape)
            labels["img"] = np.clip(image * gain + offset + noise, 0, 255).astype(np.uint8)
        return labels


class QuarterTurns:
    """Rotate detection images and boxes without interpolating the fabric texture."""

    def __init__(self, probability):
        self.probability = probability

    def __call__(self, labels):
        import numpy as np

        if np.random.random() >= self.probability:
            return labels
        image = labels["img"]
        instances = labels["instances"]
        height, width = image.shape[:2]
        instances.convert_bbox("xyxy")
        instances.denormalize(width, height)
        x1, y1, x2, y2 = instances.bboxes.T
        if np.random.random() < .5:
            labels["img"] = np.ascontiguousarray(np.rot90(image, -1))
            instances.update(np.column_stack((height-y2, x1, height-y1, x2)))
        else:
            labels["img"] = np.ascontiguousarray(np.rot90(image))
            instances.update(np.column_stack((y1, width-x2, y2, width-x1)))
        labels["resized_shape"] = labels["img"].shape[:2]
        return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--weights-sha256")
    parser.add_argument("--weights-source")
    parser.add_argument("--architecture", help="Recorded model name for checkpoints without YAML filename metadata")
    parser.add_argument("--scratch-parent", type=Path, help="Lineage of the project's scratch-trained starting checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu, or CUDA device index")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--freeze", type=int)
    parser.add_argument("--lr", type=float, default=.002)
    parser.add_argument("--warmup-bias-lr", type=float, default=.1)
    parser.add_argument("--quarter-turn", type=float, default=0, help="Probability of a 90-degree rotation in either direction")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0, help="Number of training data loader workers")
    parser.add_argument("--cache", choices=("none", "ram", "disk"), default="none")
    parser.add_argument("--thin-detail", action="store_true",
                        help="Use milder spatial and color changes for fine garment threads")
    parser.add_argument("--resume", action="store_true", help="Restore the latest complete epoch in this run")
    parser.add_argument("--mask-ratio", type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()
    transfer = args.weights is not None
    if transfer != bool(args.weights_sha256) or transfer != bool(args.weights_source):
        parser.error("--weights, --weights-sha256 and --weights-source must be supplied together")
    if not transfer and args.freeze not in (None, 0):
        parser.error("Scratch training requires a trainable backbone")
    if args.scratch_parent and not transfer:
        parser.error("--scratch-parent requires checkpoint inputs")
    if not 0 <= args.quarter_turn <= 1:
        parser.error("--quarter-turn must be between 0 and 1")

    import cv2
    import torch
    import psutil
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.models.yolo.segment import SegmentationTrainer
    from ultralytics.utils import SETTINGS

    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    task = audit.get("task", "detect")
    if task not in ("detect", "segment"):
        raise ValueError(f"Unsupported training task: {task}")
    if task == "segment" and args.quarter_turn:
        parser.error("--quarter-turn currently supports box annotations only")

    class FabricTrainer(SegmentationTrainer if task == "segment" else DetectionTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            """Keep the library's box-aware transforms and add training-only sensor variation."""
            dataset = super().build_dataset(img_path, mode, batch)
            if mode == "train":
                if args.quarter_turn:
                    dataset.transforms.insert(-1, QuarterTurns(args.quarter_turn))
                dataset.transforms.insert(-1, PhotometricVariation())
            return dataset

    if args.device == "auto":
        args.device = "0" if torch.cuda.is_available() else "cpu"
    if args.device != "cpu" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment. Use --device cpu.")
    if transfer and sha256(args.weights) != args.weights_sha256.lower():
        raise ValueError("Starting checkpoint SHA-256 mismatch.")
    parent = None
    if args.scratch_parent:
        parent = json.loads(args.scratch_parent.read_text(encoding="utf-8"))
        if not has_scratch_origin(parent) or parent["checkpoint_sha256"] != args.weights_sha256.lower():
            raise ValueError("Starting checkpoint must match a completed scratch-trained lineage.")
        if parent["dataset_version"] != audit["dataset_version"]:
            raise ValueError("Use the same audited splits for continuation from the scratch checkpoint.")
    dataset = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    names = dataset["names"]
    if isinstance(names, dict):
        names = [names[index] for index in range(len(names))]
    if names != audit["class_names"]:
        raise ValueError("Prepared class map does not match its audit.")

    output = args.output.resolve()
    if output.name == "model":
        parser.error("Choose an output directory name other than 'model'; Ultralytics reserves it.")
    output.mkdir(parents=True, exist_ok=args.resume)
    lineage_path = output / "lineage.json"
    resume_path = output / "weights/resume.pt"
    device_cpu = args.device == "cpu"
    ram = psutil.virtual_memory()
    vram = None if device_cpu else torch.cuda.get_device_properties(int(args.device)).total_memory
    default_batch = (4 if ram.available < 3 * 1024**3 else 8) if device_cpu else (8 if vram < 8 * 1024**3 else 16)
    # Keep each batch within memory while accumulating gradients toward the
    # nominal batch size. The cosine schedule reduces updates near convergence.
    config = {
        "data": str(args.data.resolve()),
        "epochs": args.epochs if args.epochs is not None else (16 if device_cpu else 80),
        "imgsz": args.imgsz if args.imgsz is not None else (288 if device_cpu else 640),
        "batch": args.batch if args.batch is not None else default_batch,
        "freeze": args.freeze if args.freeze is not None else (10 if transfer and device_cpu else 0),
        "device": args.device,
        "seed": args.seed,
        "workers": args.workers,
        "cache": args.cache if args.cache != "none" else False,
        "optimizer": "AdamW",
        "lr0": args.lr,
        "lrf": .08,
        "nbs": 16,
        "warmup_epochs": 1.0,
        "warmup_bias_lr": args.warmup_bias_lr,
        "cls_pw": .45,  # Temper inverse-frequency class weights for the imbalanced labels.
        "degrees": 7.0,
        "translate": .06,
        "scale": .25,
        "fliplr": .5,
        "flipud": .15,
        "hsv_h": .01,
        "hsv_s": .25,
        "hsv_v": .20,
        "mosaic": 0.0,
        "mixup": 0.0,
        "amp": transfer and parent is None and not device_cpu,
        "deterministic": True,
        "pretrained": transfer,
        "plots": True,
        "cos_lr": True,
        "patience": 10,
        "save": True,
        "save_period": -1,
        "val": True,
        "project": str(output.parent),
        "name": output.name,
        "exist_ok": True,
    }
    if task == "segment":
        config.update(mask_ratio=args.mask_ratio, overlap_mask=False)
    if args.thin_detail:
        # Strong rescaling and rotation can erase a thin thread during interpolation.
        config.update(degrees=4.0, translate=.03, scale=.12, flipud=0.0, hsv_s=.15, hsv_v=.12)
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    SETTINGS.update({"sync": False, "wandb": False, "comet": False, "mlflow": False, "tensorboard": False})
    if not transfer or parent:
        load_checkpoint = torch.load
        starting_weights = args.weights.resolve() if parent else None

        def load_run_checkpoint(file, *positional, **keywords):
            path = Path(file).resolve() if isinstance(file, (str, os.PathLike)) else None
            if path is None or (path != starting_weights and output not in path.parents):
                raise RuntimeError("Scratch training cannot load external checkpoints")
            return load_checkpoint(file, *positional, **keywords)

        torch.load = load_run_checkpoint
        torch.manual_seed(args.seed)

    architecture = "yolo11n-seg.yaml" if task == "segment" else "yolo11n.yaml"
    restore_epoch = args.resume and resume_path.is_file()
    if args.resume:
        previous = json.loads(lineage_path.read_text(encoding="utf-8"))
        if (previous["status"] == "completed"
                or previous["data_yaml_sha256"] != sha256(args.data)
                or previous["audit_sha256"] != sha256(args.audit)
                or previous["initial_checkpoint_sha256"] != (args.weights_sha256.lower() if transfer else None)
                or previous.get("thin_detail", False) != args.thin_detail
                or previous.get("quarter_turn_probability", 0) != args.quarter_turn):
            raise ValueError("Resume requires an incomplete run and identical data and initialization.")
        if not restore_epoch and (output / "weights/best.pt").is_file():
            raise ValueError("The optimizer checkpoint is missing. Preserve this run and choose a new output directory.")
        config = previous["config"]
        device_cpu = config["device"] == "cpu"
    starting_weights = resume_path if restore_epoch else args.weights
    model = YOLO(str(starting_weights.resolve()) if starting_weights else architecture)
    if model.task != task:
        raise ValueError(f"{model.task} checkpoint cannot initialize the {task} training task.")
    if parent and list(model.names.values()) != names:
        raise ValueError("Starting checkpoint class IDs differ from the prepared dataset.")
    lineage = {
        "schema_version": 2,
        "status": "training",
        "initialization": ("Transfer learning with a hash-verified, locally imported checkpoint"
                           if transfer else "Random initialization from YOLO11 architecture YAML"),
        "initial_checkpoint_source": args.weights_source,
        "initial_checkpoint_sha256": args.weights_sha256.lower() if transfer else None,
        "architecture": (args.architecture or Path(model.model.yaml.get("yaml_file") or args.weights.name).stem)
                        if transfer else Path(architecture).stem,
        "task": task,
        "class_names": names,
        "dataset_version": audit["dataset_version"],
        "data_yaml_sha256": sha256(args.data),
        "audit_sha256": sha256(args.audit),
        "config": config,
        "photometric_variation": {"probability": .2, "gain": [.9, 1.1], "offset": [-10, 10], "noise_std": [.5, 2.5]},
        "quarter_turn_probability": args.quarter_turn,
        "thin_detail": args.thin_detail,
        "platform": platform.platform(),
        "hardware": {"logical_cpus": os.cpu_count(), "ram_bytes": ram.total,
                     "available_ram_bytes": ram.available, "gpu_vram_bytes": vram},
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "ultralytics", "numpy")},
    }
    if parent:
        lineage["initialization"] = "Fine-tuned from an existing FabricVision scratch-trained checkpoint"
        lineage["scratch_parent"] = {
            key: parent[key] for key in ("status", "config", "checkpoint_sha256", "initial_checkpoint_sha256",
                                         "initial_state_sha256", "training_initial_state_sha256", "scratch_parent")
            if key in parent
        }
    if args.resume:
        lineage = previous
        lineage.update(status="training")
        lineage.pop("error", None)
    write_json(lineage_path, lineage)

    def record_runtime(trainer):
        if device_cpu:
            torch.set_num_threads(args.threads)
        lineage["actual_device"] = str(trainer.device)
        lineage["torch_cpu_threads"] = torch.get_num_threads()
        if not transfer and not restore_epoch:
            state_hash = hashlib.sha256()
            for name, tensor in trainer.model.state_dict().items():
                state_hash.update(name.encode())
                state_hash.update(tensor.detach().cpu().numpy().tobytes())
            lineage["training_initial_state_sha256"] = state_hash.hexdigest()
        write_json(output / "lineage.json", lineage)

    model.add_callback("on_pretrain_routine_end", record_runtime)

    def save_resume_checkpoint(trainer):
        # Preserve the optimizer and epoch before final evaluation strips them.
        temporary = resume_path.with_suffix(".tmp")
        shutil.copyfile(trainer.last, temporary)
        temporary.replace(resume_path)

    model.add_callback("on_model_save", save_resume_checkpoint)
    try:
        if restore_epoch:
            model.train(trainer=FabricTrainer, resume=str(resume_path), data=config["data"], save_dir=str(output))
        else:
            model.train(trainer=FabricTrainer, **config)
        best = output / "weights/best.pt"
        lineage.update(status="completed", checkpoint="weights/best.pt", checkpoint_sha256=sha256(best))
    except BaseException as error:
        lineage.update(status="failed", error=str(error))
        raise
    finally:
        write_json(output / "lineage.json", lineage)


if __name__ == "__main__":
    main()
