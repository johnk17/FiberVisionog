"""Ground possible loose threads and fraying with a local vision model."""

import asyncio
import base64
import hashlib
import io
import json
import logging
import os
import secrets
import socket
import subprocess
import time
from contextlib import suppress
from pathlib import Path

import cv2
import httpx
from PIL import Image

log = logging.getLogger(__name__)
MODEL_NAME = "Qwen3-VL-2B-Instruct"
LABELS = {"loose_thread": "Loose thread", "frayed_edge": "Frayed edge"}
FILES = {
    "qwen.gguf": "089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae",
    "vision.gguf": "f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82",
}
PROMPT = (
    "Inspect the photograph for actual loose sewing threads or frayed garment edges. A loose thread is an "
    "individual thin strand that protrudes from an edge or curls over the surface without following the stitching. "
    "A frayed edge has irregular dangling fibers from the edge of the pictured textile. Ignore cloth folds, "
    "shadows, intact stitching, intentional fringe and lines in the background. Localize each clearly visible "
    "defect using a tight box in the full image. Return up to four objects, or an empty list when there are none. "
    "Use bbox_2d as integers [left, top, right, bottom] on a normalized 0 to 1000 grid, and label as "
    "loose_thread or frayed_edge. Return only the JSON array."
)
SCHEMA = {
    "type": "array", "maxItems": 4,
    "items": {
        "type": "object", "additionalProperties": False, "required": ["bbox_2d", "label"],
        "properties": {
            "bbox_2d": {"type": "array", "minItems": 4, "maxItems": 4,
                        "items": {"type": "integer", "minimum": 0, "maximum": 1000}},
            "label": {"enum": list(LABELS)},
        },
    },
}


def overlaps_same_finding(first, second):
    if first["label"] != second["label"]:
        return False
    x1, y1, x2, y2 = first["box"]
    a1, b1, a2, b2 = second["box"]
    common = max(0, min(x2, a2)-max(x1, a1)) * max(0, min(y2, b2)-max(y1, b1))
    smaller = min((x2-x1)*(y2-y1), (a2-a1)*(b2-b1))
    return smaller > 0 and common / smaller >= 1/3


def regular_stitch_row(findings, width, height):
    small = [(index, row["box"]) for index, row in enumerate(findings) if row["label"] == "Loose thread"
             and row["box"][2]-row["box"][0] <= .075*width and row["box"][3]-row["box"][1] <= .075*height]
    repeated = set()
    for along, across in ((0, 1), (1, 0)):
        ordered = sorted(small, key=lambda item: item[1][along])
        chain = []
        for (i, a), (j, b) in zip(ordered, ordered[1:]):
            span_a, span_b = a[along+2]-a[along], b[along+2]-b[along]
            height_a, height_b = a[across+2]-a[across], b[across+2]-b[across]
            aligned = (max(span_a, span_b) <= 1.25*min(span_a, span_b)
                       and max(height_a, height_b) <= 1.25*min(height_a, height_b)
                       and abs(a[across]-b[across]) <= .25*min(height_a, height_b)
                       and abs(a[along+2]-b[along]) <= .35*min(span_a, span_b))
            if aligned:
                chain = [*chain, j] if chain else [i, j]
                if len(chain) >= 3:
                    repeated.update(chain)
            else:
                chain = []
    return [row for index, row in enumerate(findings) if index not in repeated]


def parse_findings(raw, width, height):
    data = json.loads(raw)
    if not isinstance(data, list) or len(data) > 4:
        raise ValueError("Unexpected garment review response")
    findings = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("Invalid garment review finding")
        label, box = item["label"], item["bbox_2d"]
        if label not in LABELS or len(box) != 4 or any(type(value) is not int or not 0 <= value <= 1000 for value in box):
            raise ValueError("Invalid garment review finding")
        x1, y1, x2, y2 = box
        if x1 >= x2 or y1 >= y2:
            raise ValueError("Invalid garment review box")
        if (x1 <= 8 and x2 >= 992) or (y1 <= 8 and y2 >= 992):
            continue  # This pass looks for localized strands and edge sections.
        finding = {"label": LABELS[label], "box": [round(x1 * width / 1000), round(y1 * height / 1000),
                                                   round(x2 * width / 1000), round(y2 * height / 1000)]}
        source_x1, source_y1, source_x2, source_y2 = finding["box"]
        if source_x1 < source_x2 and source_y1 < source_y2 and not any(overlaps_same_finding(finding, row) for row in findings):
            findings.append(finding)
    return regular_stitch_row(findings, width, height)


def annotate(image, findings):
    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    color = (55, 207, 255)
    for finding in findings:
        x1, y1, x2, y2 = finding["box"]
        cv2.rectangle(image, (x1, y1), (min(width - 1, x2), min(height - 1, y2)), color, 2)
        label = f"Review: {finding['label']}"
        (label_width, label_height), baseline = cv2.getTextSize(label, font, .55, 1)
        x = min(x1, max(0, width - label_width - 8))
        y = max(label_height + 5, y1 - 5)
        cv2.rectangle(image, (x, y - label_height - 5), (x + label_width + 8, y + baseline), (22, 25, 27), -1)
        cv2.putText(image, label, (x + 4, y - 1), font, .55, color, 1, cv2.LINE_AA)


class GarmentReview:
    def __init__(self):
        self.process = None
        self.url = None
        self.key = None

    @property
    def ready(self):
        return self.url is not None and self.process.poll() is None

    def start(self):
        location = os.getenv("FV_GARMENT_MODEL")
        if not location:
            return
        root = Path(location).resolve()
        try:
            for filename, expected in FILES.items():
                with (root / filename).open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        raise ValueError(f"Model hash mismatch for {filename}")
            executable = root / "llama" / ("llama-server.exe" if os.name == "nt" else "llama-server")
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            self.key = secrets.token_hex(32)
            command = [str(executable), "--host", "127.0.0.1", "--port", str(port),
                       "-m", str(root / "qwen.gguf"), "--mmproj", str(root / "vision.gguf"),
                       "--alias", "garment-vision", "--api-key", self.key, "--no-mmproj-offload",
                       "-ngl", "0", "-t", "4", "-tb", "4", "-c", "4096", "-np", "1"]
            with (root / "service.log").open("ab") as log_file:
                self.process = subprocess.Popen(command, cwd=root, stdout=log_file, stderr=subprocess.STDOUT,
                                                stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            endpoint = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 30
            with httpx.Client(base_url=endpoint, trust_env=False, timeout=1) as client:
                while self.process.poll() is None and time.monotonic() < deadline:
                    try:
                        status = client.get("/v1/models", headers={"Authorization": f"Bearer {self.key}"})
                        if status.is_success and status.json()["data"][0]["id"] == "garment-vision":
                            self.url = endpoint
                            return
                    except httpx.HTTPError:
                        pass
                    time.sleep(.3)
            raise RuntimeError("The local garment review model did not start")
        except (OSError, ValueError, RuntimeError, KeyError, IndexError):
            log.exception("Garment review startup failed")
            self.close()

    def close(self):
        self.url = self.key = None
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process = None

    async def complete(self, payload, stop):
        async with httpx.AsyncClient(base_url=self.url, trust_env=False, timeout=150,
                                     headers={"Authorization": f"Bearer {self.key}"}) as client:
            pending = asyncio.create_task(client.post("/v1/chat/completions", json=payload))
            try:
                while not pending.done():
                    if stop is not None and stop.is_set():
                        return None
                    await asyncio.wait((pending,), timeout=.2)
                return pending.result().raise_for_status().json()
            finally:
                if not pending.done():
                    pending.cancel()
                    with suppress(asyncio.CancelledError):
                        await pending

    def inspect(self, image, stop=None):
        started = time.perf_counter()
        height, width = image.shape[:2]
        scale = min((1_150_000 / (width * height)) ** .5, 1920 / max(width, height))
        try:
            rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            resized = rgb.resize((max(1, round(width*scale)), max(1, round(height*scale))), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            resized.save(buffer, format="JPEG", quality=94)
            photo = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
            payload = {
                "model": "garment-vision", "temperature": 0, "max_tokens": 256,
                "response_format": {"type": "json_schema", "json_schema": {"name": "garment_review", "schema": SCHEMA}},
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": photo}}, {"type": "text", "text": PROMPT},
                ]}],
            }
            response = asyncio.run(self.complete(payload, stop))
            if response is None:
                return {"state": "cancelled", "model": MODEL_NAME, "findings": []}
            findings = parse_findings(response["choices"][0]["message"]["content"], width, height)
            return {"state": "completed", "model": MODEL_NAME, "findings": findings,
                    "elapsed_ms": (time.perf_counter()-started)*1000}
        except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError):
            log.exception("Garment review failed")
            return {"state": "unavailable", "model": MODEL_NAME, "findings": []}


garment_review = GarmentReview()
