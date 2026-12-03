"""Single production FabriD training path using the native Ultralytics trainer."""

import csv
import json
import logging
import math
import time

from .fabrid_release import (
    RECOVERY_FILES, VERSION, WEIGHTS_SHA, file_hash, pinned_snapshot_marker, read_json,
    read_resume, snapshot_dir, snapshot_files, verify_model,
)
from .learning_evidence import OptimizerEvidence
from .fabrid_precision import (
    NumericalInstability, TrainingHealth, loss_values, observe_input, precision_setting, tensor_stats, write_report,
)

LOG = logging.getLogger(__name__)

# Preserve the audited AWS baseline. Geometry changes require a new validation experiment.
FIT_SETTINGS = {
    "imgsz": 640, "batch": 8, "seed": 42, "freeze": 0, "optimizer": "AdamW",
    "pretrained": True, "lr0": .001, "lrf": .08, "nbs": 16, "warmup_epochs": 1.0,
    "warmup_bias_lr": .001, "patience": 20, "cos_lr": True, "cls_pw": .45, "deterministic": True,
    "degrees": 7., "translate": .06, "scale": .25, "fliplr": .5, "flipud": .15,
    "hsv_h": .01, "hsv_s": .25, "hsv_v": .20, "mosaic": 0.0, "mixup": 0.0,
    "save": True, "val": True, "plots": True,
}


def verify_snapshot(source, *, epoch=None, amp, identity, marker_path=None):
    receipt = read_json(marker_path or source / "checkpoint.json")
    files = snapshot_files(receipt)
    if receipt["identity"] != identity:
        raise ValueError("Recovery dataset, package, mode or checkpoint manifest differs.")
    generation = snapshot_dir(source, receipt)
    if any(file_hash(generation / name) != digest for name, digest in files.items()):
        raise ValueError("Recovery snapshot contains mismatched files.")
    checkpoint = read_resume(generation / "resume.pt", epoch=receipt["epoch"], amp=amp)
    if epoch is not None and checkpoint["epoch"] != epoch:
        raise ValueError("Recovery epoch differs from the approved epoch.")
    verify_model(generation / "best.pt")
    return generation, checkpoint


def run_training(data, weights, work, checkpoints, receipt, *, publish, device, mode, imgsz,
                 recovery=None, recovery_hash=None, package_digest=None, deadline=None,
                 interrupted=lambda: False, pause_epoch=None, learning_epochs=None,
                 precision=None, probe_report=None, initial_scale=None, probe_deadline=None):
    import cv2
    import torch
    import torchvision
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS

    gpu = device != "cpu"
    precision = precision or ("fp16" if gpu else "fp32")
    amp = precision_setting(precision, gpu=gpu)
    versions = (torch.__version__.split("+")[0], torchvision.__version__.split("+")[0], ultralytics.__version__)
    if versions != ("2.5.1", "0.20.1", VERSION):
        raise RuntimeError(f"Unexpected Torch / torchvision / Ultralytics: {versions}")
    if gpu:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one CUDA device.")
        print(f"FIBERVISION_GPU={torch.cuda.get_device_name(0)} CUDA={torch.version.cuda}", flush=True)
    SETTINGS.update(dict(sync=False, wandb=False, comet=False, mlflow=False, tensorboard=False))
    torch.set_num_threads(4)
    cv2.setNumThreads(1)

    if file_hash(weights) != WEIGHTS_SHA:
        raise ValueError("Expected official pretrained YOLOv8s weights.")
    source = YOLO(str(weights))
    # Native YOLO.train replaces the wrapper's .model before callbacks run.
    pretrained_model = source.model
    run = work / "run"
    if learning_epochs is not None and (mode != "learning" or not 1 <= learning_epochs <= 30):
        raise ValueError("Only the bounded learning diagnostic can specify its epoch count.")
    epochs = learning_epochs or (100 if mode == "full" else 2)
    expected = {**FIT_SETTINGS, "imgsz": imgsz, "epochs": epochs, "amp": amp}
    identity = {"dataset_version": read_json(receipt)["manifest_sha256"], "package": package_digest,
                "mode": mode, "settings": expected, "weights_sha256": WEIGHTS_SHA}
    proof = run / "backbone-update.json"
    model = source
    recovered = None
    if recovery is not None:
        marker_path = pinned_snapshot_marker(recovery, recovery_hash)
        previous, recovered = verify_snapshot(recovery, amp=amp, identity=identity, marker_path=marker_path)
        if recovered["epoch"] + 1 >= epochs or any(recovered["train_args"].get(key) != value
                                                    for key, value in expected.items()):
            raise ValueError("Recovery checkpoint has finished training or has different training arguments.")
        publish(previous / "best.pt", run / "weights/best.pt")
        publish(previous / "results.csv", run / "results.csv")
        if proof.name in read_json(marker_path)["files"]:
            publish(previous / proof.name, proof)
        model = YOLO(str(previous / "resume.pt"))

    diagnostic = None
    health = None
    handles = []
    batches = []
    epoch_started = None
    longest_epoch = 0.
    saved_epoch = -1

    def initialize(trainer):
        nonlocal diagnostic, health
        if recovered is not None:
            state = len(trainer.optimizer.state)
            rates = [group["lr"] for group in trainer.optimizer.param_groups]
            report = {"start_epoch": trainer.start_epoch, "scheduler_epoch": trainer.scheduler.last_epoch,
                      "optimizer_states": state, "learning_rates": rates,
                      "scaler_restored": bool(trainer.scaler.state_dict())}
            if (trainer.start_epoch != recovered["epoch"] + 1 or state != len(recovered["optimizer"]["state"])
                    or trainer.scheduler.last_epoch != recovered["epoch"]
                    or rates != [group["lr"] for group in recovered["optimizer"]["param_groups"]]
                    or trainer.scaler.state_dict() != (recovered.get("scaler") or {})):
                raise RuntimeError("Native resume did not restore the approved optimizer/scheduler/scaler state.")
            (run / "resume-evidence.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"FIBERVISION_RESUMED={json.dumps(report)}", flush=True)
        if gpu or probe_report is not None:
            health = TrainingHealth(trainer, amp, diagnostic=probe_report is not None, initial_scale=initial_scale)
            if gpu:
                torch.cuda.reset_peak_memory_stats(trainer.device)

            def observe_forward(module, args):
                if not module.training or not isinstance(args[0], dict):
                    return
                if health.autocast is None:
                    health.check_autocast(trainer.device.type)
                if probe_report is not None:
                    observed = observe_input(args[0])
                    batches.append(observed)
                    if not observed["targets_valid"]:
                        raise NumericalInstability("Invalid diagnostic images or detection targets.")

            handles.append(trainer.model.register_forward_pre_hook(observe_forward))
            if probe_report is not None:
                def observe_activation(label):
                    def hook(module, _args, value):
                        if module.training and batches and isinstance(value, torch.Tensor):
                            batches[-1].setdefault("activations", {})[label] = {
                                "dtype": str(value.dtype), **tensor_stats(value)}
                    return hook

                for index in (0, 4, 9, 15, 21):
                    layer = trainer.model.model[index]
                    handles.append(layer.register_forward_hook(observe_activation(f"model.{index}")))
        try:
            diagnostic = OptimizerEvidence(trainer, pretrained_model, resumed=recovered is not None)
        except Exception as error:
            if gpu:
                raise NumericalInstability(f"Cannot initialize pretrained update witnesses: {error}") from error
            LOG.warning("Optimizer evidence could not initialize: %s", error)

    def start_epoch(trainer):
        nonlocal epoch_started
        epoch_started = time.monotonic()

    def bind(trainer):
        if health is not None and trainer.args.batch != expected["batch"]:
            raise NumericalInstability("Native trainer reduced the approved physical batch after a GPU memory error.")
        if probe_deadline is not None and time.monotonic() >= probe_deadline:
            raise NumericalInstability("The numerical diagnostic reached its internal runtime budget.")
        if probe_report is not None and interrupted():
            raise InterruptedError("Stop requested during the numerical diagnostic.")
        if diagnostic is not None:
            try:
                diagnostic.bind(trainer)
            except Exception as error:
                LOG.warning("Optimizer evidence could not follow the optimizer: %s", error)

    def stop_on_interrupt(trainer):
        if probe_report is not None and batches:
            batches[-1]["native_losses"] = loss_values(trainer.loss_items)
        if interrupted() and (saved_epoch >= 0 or recovered is not None):
            raise InterruptedError("Stop requested. The previously committed checkpoint remains available.")

    def saved(trainer):
        nonlocal saved_epoch
        with (run / "results.csv").open(newline="", encoding="utf-8") as stream:
            last = list(csv.DictReader(stream))[-1]
        losses = [float(value) for name, value in last.items() if "/loss" in name or "_loss" in name]
        if not losses or not all(map(math.isfinite, losses)):
            raise RuntimeError("Native epoch loss is missing or nonfinite. No new checkpoint was committed.")
        if diagnostic is not None and diagnostic.report and not proof.is_file():
            try:
                report = diagnostic.report
                proof.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                print(f"FIBERVISION_BACKBONE_UPDATE={json.dumps(report)}", flush=True)
            except OSError as error:
                LOG.warning("Could not write optional optimizer evidence: %s", error)
        generation = snapshot_dir(checkpoints, {"epoch": trainer.epoch})
        generation.mkdir(parents=True, exist_ok=False)
        publish(trainer.last, generation / "resume.pt", verify=lambda p: read_resume(p, epoch=trainer.epoch, amp=amp))
        publish(trainer.best, generation / "best.pt", verify=verify_model)
        publish(run / "results.csv", generation / "results.csv")
        publish(receipt, generation / receipt.name)
        files = {name: file_hash(generation / name) for name in RECOVERY_FILES}
        if proof.is_file():
            try:
                publish(proof, generation / proof.name)
                files[proof.name] = file_hash(generation / proof.name)
            except OSError as error:
                LOG.warning("Could not publish optional optimizer evidence: %s", error)
        marker = run / "checkpoint.json"
        marker.write_text(json.dumps({"epoch": trainer.epoch, "identity": identity, "files": files}, indent=2),
                          encoding="utf-8")
        publish(marker, generation / marker.name)
        publish(marker, checkpoints / marker.name)
        saved_epoch = trainer.epoch
        print(f"FIBERVISION_EPOCH={saved_epoch + 1}", flush=True)

    def time_boundary(trainer):
        nonlocal longest_epoch
        if saved_epoch != trainer.epoch or epoch_started is None:
            return
        longest_epoch = max(longest_epoch, time.monotonic() - epoch_started)
        if (interrupted() or (deadline is not None and time.monotonic() + 1.25 * longest_epoch >= deadline)
                or trainer.epoch + 1 == pause_epoch):
            trainer.stop = True
            print("FIBERVISION_STOP_AT_SAVED_EPOCH", flush=True)

    model.add_callback("on_pretrain_routine_end", initialize)
    model.add_callback("on_train_epoch_start", start_epoch)
    model.add_callback("on_train_batch_start", bind)
    model.add_callback("on_train_batch_end", stop_on_interrupt)
    model.add_callback("on_model_save", saved)
    model.add_callback("on_fit_epoch_end", time_boundary)
    outcome = "interrupted"
    tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        if gpu and precision == "fp32":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        if recovered is None:
            model.train(**expected, data=str(data), device=device, workers=2 if gpu else 0,
                        project=str(work), name="run", exist_ok=True)
        else:
            model.train(resume=True, data=str(data), device=device, save_dir=str(run))
        if gpu and (health is None or health.successful == 0 or not proof.is_file()):
            raise NumericalInstability("No independently witnessed native AdamW learning before training ended.")
        outcome = "passed"
    except Exception as error:
        outcome = f"{type(error).__name__}: {error}"
        raise
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
        for handle in handles:
            handle.remove()
        if health is not None:
            health.trainer.optimizer_step = health.native_step
        if gpu or probe_report is not None:
            report = {"precision": precision, "outcome": outcome, "batches": batches,
                      "health": health.report() if health is not None else None}
            if diagnostic is not None and diagnostic.report is not None:
                report["optimizer_witnesses"] = diagnostic.report
            destination = probe_report or (checkpoints / "training-health.json")
            write_report(destination, report)
            if outcome == "passed":
                publish(destination, run / "training-health.json")
            print(f"FIBERVISION_TRAINING_HEALTH={json.dumps({k: v for k, v in report.items() if k in ('precision', 'outcome')})}",
                  flush=True)
    if saved_epoch < 0:
        raise RuntimeError("Training completed without a recoverable checkpoint.")
    generation = snapshot_dir(checkpoints)
    return run, generation / "best.pt", generation / "resume.pt"
