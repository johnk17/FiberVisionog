"""Validate the recorded initialization of a completed training run."""

import re


def is_evaluated_snapshot(lineage: dict) -> bool:
    """Recognize saved best weights from an interrupted transfer-learning run."""
    selected = lineage.get("selected_epoch")
    completed = lineage.get("completed_epochs")
    return (
        lineage.get("evaluation_snapshot") is True
        and lineage.get("status") == "interrupted"
        and isinstance(selected, int) and isinstance(completed, int)
        and 0 < selected <= completed
    )


def has_training_origin(lineage: dict) -> bool:
    """Accept scratch runs or explicit transfer runs with recorded source and digest."""
    if "scratch_parent" in lineage or lineage.get("initial_checkpoint_sha256") is None:
        return has_scratch_origin(lineage)
    return (
        lineage.get("schema_version") == 2
        and (lineage.get("status") == "completed" or is_evaluated_snapshot(lineage))
        and lineage.get("config", {}).get("pretrained") is True
        and bool(lineage.get("initial_checkpoint_source"))
        and bool(re.fullmatch(r"[0-9a-f]{64}", lineage.get("initial_checkpoint_sha256") or ""))
    )


def has_scratch_origin(lineage: dict) -> bool:
    if lineage.get("status") != "completed":
        return False
    origin = lineage.get("initial_checkpoint_sha256")
    if origin is None:
        return (
            lineage.get("config", {}).get("pretrained") is False
            and bool(lineage.get("training_initial_state_sha256") or lineage.get("initial_state_sha256"))
        )
    parent = lineage.get("scratch_parent", {})
    return parent.get("checkpoint_sha256") == origin and has_scratch_origin(parent)
