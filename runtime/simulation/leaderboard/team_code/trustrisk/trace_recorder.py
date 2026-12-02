from __future__ import print_function

"""Append replayable SceneFrame records from a live integration."""

import json
from pathlib import Path

try:
    from .research_contracts import PredictionSet, SceneFrame
except (ImportError, ValueError):
    from research_contracts import PredictionSet, SceneFrame


class DecisionTraceWriter(object):
    def __init__(self, path, flush_every=1):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a", encoding="utf-8")
        self.flush_every = max(1, int(flush_every))
        self.count = 0

    def write(self, frame):
        if not isinstance(frame, SceneFrame):
            frame = SceneFrame.from_dict(frame)
        self.handle.write(json.dumps(
            frame.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")
        self.count += 1
        if self.count % self.flush_every == 0:
            self.handle.flush()

    def write_legacy(self, timestamp, ego_speed, raw_waypoints, predictions,
                     source="kinematic_baseline", desired_speed=None,
                     metadata=None):
        """Record the existing V2Xverse prediction objects without mutation."""
        prediction_set = PredictionSet.from_legacy(
            source, predictions, timestamp=timestamp)
        self.write(SceneFrame(
            timestamp=timestamp,
            ego_speed=ego_speed,
            raw_waypoints=raw_waypoints,
            prediction_sets={source: prediction_set},
            desired_speed=desired_speed,
            metadata=metadata,
        ))

    def close(self):
        if not self.handle.closed:
            self.handle.flush()
            self.handle.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
