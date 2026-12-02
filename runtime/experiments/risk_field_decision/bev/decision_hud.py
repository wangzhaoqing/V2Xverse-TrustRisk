"""Read complete, frame-indexed decision records from the evaluator."""
import json


class DecisionHud:
    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.records = {}

    def get(self, frame):
        if self.path.exists():
            with self.path.open() as stream:
                stream.seek(self.offset)
                while True:
                    start = stream.tell()
                    line = stream.readline()
                    if not line or not line.endswith('\n'):
                        self.offset = start
                        break
                    row = json.loads(line)
                    self.records[row['frame']] = row
                    self.offset = stream.tell()
        row = self.records.get(frame)
        for key in list(self.records):
            if key < frame-200:
                del self.records[key]
        return row
