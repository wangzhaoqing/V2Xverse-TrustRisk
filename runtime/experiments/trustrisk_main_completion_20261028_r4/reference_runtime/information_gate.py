"""Live model-output timing with privileged GT identity association, not a method."""
import json
import math
from opportunity_audit import associate, POLICY

VERSION = 'LIVE_FUSED_CONFIRMATION_REFERENCE_V1'


class Gate:
    def __init__(self):
        self.motion_time = None
        self.previous = None
        self.opened = None
        self.last_step = None
        self.last_frame = None

    def advance(self, row, observation=None):
        if self.last_frame is not None and row['frame'] != self.last_frame + 1:
            raise ValueError('Gate world-frame discontinuity')
        self.last_frame = row['frame']
        if self.motion_time is None and row.get('target_motion_commanded') and row['target']['speed'] > .2:
            self.motion_time = row['t']
        evidence = None
        if observation is not None:
            ctx = observation['context']
            if ctx['frame'] != row['frame'] or abs(ctx['world_time'] - row['t']) > 1e-4:
                raise ValueError('Gate observation is not from current world frame')
            pose, actual = ctx['ego_pose'], row['ego']['transform']
            if math.hypot(pose['x']-actual['x'], pose['y']-actual['y']) > .01:
                raise ValueError('Gate pose mismatch')
            if self.last_step is not None and ctx['step'] <= self.last_step:
                raise ValueError('Repeated/out-of-order perception step')
            if observation.get('nonfinite_paths'):
                raise ValueError('Nonfinite gate observation')
            self.last_step = ctx['step']
            result = associate(observation, row)
            evidence = dict(frame=row['frame'], step=ctx['step'], t=row['t'],
                            elapsed=row['elapsed'], **result)
            active = self.motion_time is not None and row['t'] >= self.motion_time
            if active and result['unambiguous']:
                if (self.opened is None and self.previous is not None and
                        0 < row['t']-self.previous['t'] <= POLICY['consecutive_max_gap_s']):
                    self.opened = dict(frame=row['frame'], t=row['t'], elapsed=row['elapsed'],
                                       first=self.previous, second=evidence)
                self.previous = evidence
            else:
                self.previous = None
        return dict(version=VERSION, frame=row['frame'], elapsed=row['elapsed'],
                    motion_time=self.motion_time, evidence=evidence,
                    open=self.opened is not None, opened=self.opened,
                    authority='PRIVILEGED_TARGET_ASSOCIATION_NOT_DEPLOYED_RECOGNITION')


class ObservationReader:
    """Read exactly the newly completed observer record, never stale output."""
    def __init__(self, path):
        self.path = path
        self.offset = 0

    def current(self, provider):
        if provider != 'METHOD':return None
        if not self.path.is_file():raise ValueError('METHOD control has no perception file')
        with self.path.open('r', encoding='utf8') as stream:
            stream.seek(self.offset)
            lines = stream.readlines()
            self.offset = stream.tell()
        if len(lines) != 1 or not lines[0].endswith('\n'):
            raise ValueError('Expected exactly one new complete perception record')
        return json.loads(lines[0])
