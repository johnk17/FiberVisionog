"""Link consistent detections across nearby frames for inspection summaries."""

from collections import Counter
from dataclasses import dataclass
from math import hypot


def box_overlap(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0


def center(box):
    return (box[0]+box[2])/2, (box[1]+box[3])/2


@dataclass
class Track:
    id: int
    class_id: int
    name: str
    box: list
    first_seen: float
    last_seen: float
    peak_confidence: float
    frames: int = 1
    velocity: tuple = (0.0, 0.0)

    def predicted_box(self, timestamp):
        elapsed = timestamp - self.last_seen
        dx, dy = (v * elapsed for v in self.velocity)
        return [self.box[0]+dx, self.box[1]+dy, self.box[2]+dx, self.box[3]+dy]

    def update(self, detection, timestamp):
        previous = center(self.box)
        current = center(detection["box"])
        elapsed = timestamp - self.last_seen
        if elapsed > 0:
            self.velocity = tuple((b-a)/elapsed for a, b in zip(previous, current))
        self.box = detection["box"]
        self.last_seen = timestamp
        self.peak_confidence = max(self.peak_confidence, detection["confidence"])
        self.frames += 1


class DefectTracker:
    def __init__(self, max_gap_seconds=1.0):
        self.max_gap_seconds = max_gap_seconds
        self.active = {}
        self.tracks = []
        self.raw_count = 0

    def update(self, detections, timestamp):
        self.raw_count += len(detections)
        self.active = {key: track for key, track in self.active.items()
                       if timestamp-track.last_seen <= self.max_gap_seconds}
        matches = []
        for key, track in self.active.items():
            # Direct overlap handles stationary cloth. Extrapolation bridges short gaps on moving cloth.
            projected = track.predicted_box(timestamp)
            for index, detection in enumerate(detections):
                if detection["class_id"] != track.class_id:
                    continue
                box = detection["box"]
                overlap = max(box_overlap(track.box, box), box_overlap(projected, box))
                a, b = center(projected), center(box)
                distance = hypot(a[0]-b[0], a[1]-b[1])
                span = hypot(box[2]-box[0], box[3]-box[1])
                if overlap >= .24 or (track.frames > 1 and overlap > 0 and distance < .3*span):
                    matches.append((overlap, -distance, key, index))
        assigned_tracks, assigned_detections = set(), set()
        for _, _, key, index in sorted(matches, reverse=True):
            if key in assigned_tracks or index in assigned_detections:
                continue
            track = self.active[key]
            track.update(detections[index], timestamp)
            detections[index]["track_id"] = key
            assigned_tracks.add(key)
            assigned_detections.add(index)
        for index, detection in enumerate(detections):
            if index in assigned_detections:
                continue
            key = len(self.tracks)+1
            track = Track(key, detection["class_id"], detection["class_name"], detection["box"],
                          timestamp, timestamp, detection["confidence"])
            self.active[key] = track
            self.tracks.append(track)
            detection["track_id"] = key

    def summary(self, validated_threshold=None, include_tracks=True):
        counts = Counter(track.name for track in self.tracks)
        high = sum(validated_threshold is None or track.peak_confidence >= validated_threshold for track in self.tracks)
        result = {
            "unique_defects": len(self.tracks), "raw_detections": self.raw_count,
            "class_counts": dict(counts), "qualified_detections": high,
            "count_method": "Estimated unique tracks within the observed media",
        }
        if include_tracks:
            result["tracks"] = [
                {"track_id": track.id, "class_name": track.name, "first_seen_s": round(track.first_seen, 3),
                 "last_seen_s": round(track.last_seen, 3), "peak_confidence": track.peak_confidence,
                 "observed_frames": track.frames}
                for track in self.tracks
            ]
        return result
