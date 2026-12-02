"""Read frame progress and the native CARLA evaluator's watchdog log."""
import json
import re
import time


WATCHDOG_TIMEOUT = re.compile(rb'^Watchdog exception - Timeout of [0-9.]+ seconds occurr?ed\s*$')


class NativeProgress:
    def __init__(self, scene, log, stall_timeout=900, shutdown_grace=30):
        self.scene = scene
        self.log = log
        self.stall_timeout = stall_timeout
        self.shutdown_grace = shutdown_grace
        self.last_advance = time.monotonic()
        self.last_frame = None
        self.watchdog_seen = None
        self.offsets = {scene: 0, log: 0}

    def _complete_lines(self, path):
        try:
            stream = path.open('rb')
        except FileNotFoundError:
            return
        with stream:
            stream.seek(self.offsets[path])
            while True:
                line = stream.readline()
                if not line.endswith(b'\n'):
                    return
                self.offsets[path] = stream.tell()
                yield line

    def remaining(self, now):
        for line in self._complete_lines(self.scene):
            try:
                frame = json.loads(line)['frame']
            except (KeyError, TypeError, ValueError):
                continue
            if type(frame) is int and frame >= 0 and (self.last_frame is None or frame > self.last_frame):
                self.last_frame = frame
                self.last_advance = now
                self.watchdog_seen = None

        for line in self._complete_lines(self.log):
            if self.watchdog_seen is None and WATCHDOG_TIMEOUT.fullmatch(line.strip()):
                self.watchdog_seen = now

        remaining = self.last_advance + self.stall_timeout - now
        if remaining <= 0:
            raise TimeoutError('Native evaluator produced no advancing scene frame for {}s; last frame {}'.format(
                self.stall_timeout, self.last_frame))
        if self.watchdog_seen is not None:
            grace = self.watchdog_seen + self.shutdown_grace - now
            if grace <= 0:
                raise TimeoutError('Native evaluator logged its watchdog timeout without a later frame or EXITED '
                                   'within {}s; last frame {}'.format(self.shutdown_grace, self.last_frame))
            remaining = min(remaining, grace)
        return remaining
