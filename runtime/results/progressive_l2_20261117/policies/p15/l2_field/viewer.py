"""Loopback viewer for a growing or finished field_frames.jsonl. Runs outside CARLA."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

if __package__:
    from .field import OccupancyField
    from .planner import offset_path
else:
    from field import OccupancyField
    from planner import offset_path


class Frames:
    def __init__(self, directory):
        self.path = directory/'field_frames.jsonl'
        self.offsets = []
        self.cursor = 0
        self.last_l2 = None

    def get(self, selection, seconds, with_heat=True):
        if not self.path.exists():
            return None
        with self.path.open('rb') as stream:
            stream.seek(self.cursor)
            for line in stream:
                if not line.endswith(b'\n'):
                    break
                row = json.loads(line)
                if row['field_built']:
                    self.last_l2 = len(self.offsets)
                self.offsets.append(self.cursor)
                self.cursor += len(line)
            if not self.offsets:
                return None
            if selection == 'live':
                index = len(self.offsets)-1
            elif selection == 'l2':
                index = self.last_l2
            else:
                index = int(selection)
            if index is None:
                return None
            if not 0 <= index < len(self.offsets):
                raise ValueError('Invalid frame index')
            stream.seek(self.offsets[index])
            row = json.loads(stream.readline())
        row.update(index=index, total=len(self.offsets))
        if row['field_built']:
            # Reconstruct the unsampled geometric reference for display. Logged candidate
            # waypoints remain the authoritative, time-parameterized control trajectories.
            shapes = {}
            for candidate in row.get('candidates',[]):
                shift = candidate['shift']
                shape = candidate.get('geometry')
                if shape is None:
                    shape = offset_path(row['reference'],shift).tolist()
                key = tuple(tuple(p) for p in shape)
                shapes[key] = dict(shift=shift,xy=shape)
            row['shapes'] = list(shapes.values())
            if not with_heat:
                return row
            t = min(max(0., seconds), row['horizon'])
            x, y = np.meshgrid(np.arange(-10.,10.01,.25), np.arange(-4.,20.01,.25))
            values = OccupancyField(row['tracks'], row['dt']).query(x, y, t)
            row['heat'] = dict(x0=-10., y0=-4., spacing=.25, t=t,
                               values=np.rint(255*values).astype(int).tolist())
        return row


def serve(directory, port):
    frames = Frames(directory)
    page = Path(__file__).with_name('viewer.html').read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path == '/':
                body, mime = page, 'text/html; charset=utf-8'
            elif url.path == '/frame':
                params = parse_qs(url.query)
                try:
                    seconds = float(params.get('t', ['0'])[0])
                    if not np.isfinite(seconds):
                        raise ValueError('Invalid time')
                    frame = frames.get(params.get('i', ['live'])[0], seconds)
                except ValueError as error:
                    self.send_error(400, str(error))
                    return
                body, mime = json.dumps(frame, separators=(',', ':')).encode(), 'application/json'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    server = HTTPServer(('127.0.0.1', port), Handler)
    print('http://127.0.0.1:{}/'.format(server.server_port), flush=True)
    server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    serve(args.directory, args.port)
