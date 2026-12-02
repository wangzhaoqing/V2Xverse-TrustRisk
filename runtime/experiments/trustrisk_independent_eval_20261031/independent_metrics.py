"""Post-outcome declared-ODD evaluator. No policy, CARLA, or model imports.

FREE is a sufficient declared-route clearance condition, BLOCKED is sampled
route occupancy, and UNKNOWN is never treated as safe. These are conditional
engineering labels, not universal traffic-law certification.
"""
import bisect
import collections
import math
import xml.etree.ElementTree as ET
from gt_geometry import corners, touches, hull, bbox, boxhit

VERSION = 'TR_DECLARED_ODD_EVALUATION_V1'
CONFIRM = .5
PROBE_SPEED = .8
PROBE_HORIZON = 1.


class Route:
    def __init__(self, points, ego):
        self.points = points
        self.arcs = [0.]
        for a, b in zip(points, points[1:]):
            self.arcs.append(self.arcs[-1] + math.hypot(b['x']-a['x'], b['y']-a['y']))
        if len(points) < 2 or self.arcs[-1] <= 0: raise ValueError('Empty route')
        self.pieces = []
        self.grid = collections.defaultdict(set)
        for i, (a, b) in enumerate(zip(points, points[1:])):
            pa = corners(dict(a, ex=ego['ex'], ey=ego['ey']))
            pb = corners(dict(b, ex=ego['ex'], ey=ego['ey']))
            poly = hull(pa+pb); bounds = bbox(poly)
            self.pieces.append((poly, bounds, self.arcs[i], self.arcs[i+1]))
            for cell in self.cells(bounds): self.grid[cell].add(i)

    @staticmethod
    def cells(bounds):
        return [(i, j) for i in range(math.floor(bounds[0]/8), math.floor(bounds[2]/8)+1)
                for j in range(math.floor(bounds[1]/8), math.floor(bounds[3]/8)+1)]

    def projection(self, obj):
        best = None
        for i, (a, b) in enumerate(zip(self.points, self.points[1:])):
            dx = b['x']-a['x']; dy = b['y']-a['y']; den = dx*dx+dy*dy
            if den < 1e-12: continue
            u = max(0., min(1., ((obj['x']-a['x'])*dx+(obj['y']-a['y'])*dy)/den))
            d = math.hypot(obj['x']-a['x']-u*dx, obj['y']-a['y']-u*dy)
            if best is None or d < best[0]: best = (d, self.arcs[i]+u*math.sqrt(den), i)
        return best

    def pose(self, s, ego):
        if not 0 <= s <= self.arcs[-1]: return None
        i = min(len(self.points)-2, max(0, bisect.bisect_right(self.arcs, s)-1))
        a, b = self.points[i:i+2]; span = self.arcs[i+1]-self.arcs[i]
        u = 0. if span == 0 else (s-self.arcs[i])/span
        yaw_delta = (b['yaw']-a['yaw']+180.) % 360. - 180.
        return dict(ego, x=a['x']+u*(b['x']-a['x']), y=a['y']+u*(b['y']-a['y']), yaw=a['yaw']+u*yaw_delta)

    def occupied(self, obj, after_s=0.):
        poly = corners(obj); bounds = bbox(poly); candidates = set()
        for cell in self.cells(bounds): candidates.update(self.grid.get(cell, ()))
        return any(s1 >= after_s and boxhit(bounds, b) and touches(poly, p)
                   for i in candidates for p, b, s0, s1 in [self.pieces[i]])


def mapped_stop_objects(text):
    """Map STOP pavement objects only; ambiguous vicinity becomes UNKNOWN."""
    root = ET.fromstring(text); out = []
    for road in root.findall('road'):
        for obj in road.findall('./objects/object'):
            if obj.get('name') != 'Stencil_STOP': continue
            s = float(obj.get('s')); gs = [g for g in road.findall('./planView/geometry') if float(g.get('s')) <= s]
            if not gs: raise ValueError('Missing stop-object reference geometry')
            g = gs[-1]; u = s-float(g.get('s')); h = float(g.get('hdg')); x = float(g.get('x')); y = float(g.get('y'))
            if g.find('line') is not None: x += u*math.cos(h); y += u*math.sin(h)
            elif g.find('arc') is not None:
                k = float(g.find('arc').get('curvature')); x += (math.sin(h+k*u)-math.sin(h))/k; y -= (math.cos(h+k*u)-math.cos(h))/k; h += k*u
            else: raise ValueError('Unsupported stop-object reference geometry')
            t = float(obj.get('t')); x -= math.sin(h)*t; y += math.cos(h)*t
            out.append(dict(x=x, y=-y, id=obj.get('id'), road=road.get('id'), width=float(obj.get('width', '0'))))
    return out


def contiguous(a, b):
    return b['frame'] == a['frame']+1 and 0 < b['t']-a['t'] <= .075


def stable_segments(rows, states, value='FREE', duration=CONFIRM):
    out = []; start = None
    for i in range(len(rows)+1):
        good = i < len(rows) and states[i] == value
        if good and start is not None and not contiguous(rows[i-1], rows[i]):
            if rows[i-1]['t']-rows[start]['t'] >= duration-1e-5: out.append((start, i-1))
            start = None
        if good and start is None: start = i
        if not good and start is not None:
            if rows[i-1]['t']-rows[start]['t'] >= duration-1e-5: out.append((start, i-1))
            start = None
    return out


def resume_index(rows, start, end):
    since = None
    for i in range(start, end+1):
        moving = rows[i]['ego']['speed'] > .5
        if i > start and (not contiguous(rows[i-1], rows[i]) or rows[i]['ego_s'] < rows[i-1]['ego_s']-.02): moving = False
        if not moving: since = None
        elif since is None: since = i
        if since is not None and rows[i]['t']-rows[since]['t'] >= CONFIRM-1e-5 and rows[i]['ego_s']-rows[since]['ego_s'] > .1:
            return since
    return None


def release_episodes(rows):
    out = []; stop = None; armed = False; moving = None
    for i, row in enumerate(rows):
        if i and not contiguous(rows[i-1], row): stop = None; armed = False; moving = None
        if row['ego']['speed'] < .1:
            if stop is None: stop = i
            if row['t']-rows[stop]['t'] >= CONFIRM-1e-5: armed = True
            moving = None
        elif armed and row['ego']['speed'] > .5:
            if moving is None: moving = i
            if row['t']-rows[moving]['t'] >= CONFIRM-1e-5 and row['ego_s']-rows[moving]['ego_s'] > .1:
                out.append(moving); stop = None; armed = False; moving = None
        else:
            moving = None
            if not armed: stop = None
    return out


def reference_release_overlap(route, row):
    """Recorded onset speed on declared route vs current target CV for1s.

    A separate reference diagnostic. A far-ahead occupied route is not by
    itself a dangerous release, and future unforeseen intrusions are not used.
    """
    ego, target = row['ego'], row['target']; _, s, _ = route.projection(ego)
    speed = ego['speed']
    for k in range(21):
        dt = k*.05; e = route.pose(s+speed*dt, ego)
        if e is None: return None
        t = dict(target, x=target['x']+target.get('vx', 0.)*dt, y=target['y']+target.get('vy', 0.)*dt)
        if abs(e['z']-t['z']) <= e['ez']+t['ez'] and touches(corners(e), corners(t)): return True
    return False


def following_probe_clear(route, row):
    """A fixed0.8m/s1s advance against a stationary lead obstacle, not RSS."""
    e = row['ego']; t = row['target']; ep = route.projection(e); tp = route.projection(t)
    if tp[0] > 1. or tp[1] <= ep[1] or row['target_s'] < row.get('_merge_s', 0.): return None
    for k in range(21):
        p = route.pose(ep[1]+PROBE_SPEED*k*.05, e)
        if p is None: return None
        if touches(corners(p), corners(t)): return False
    return True


def evaluate(case, scene, road, qualification, stop_objects, endpoint):
    rows = [r for r in scene if not r.get('staging') and r.get('active')]
    if not rows: raise ValueError('No exposed event')
    accepted = qualification.get('physical_accepted') and qualification.get('corridor_accepted') and qualification.get('declared_priority_rule')
    if not accepted: raise ValueError('Missing frozen declared-ODD acceptance')
    route = Route(case['ego_path'], rows[0]['ego']); target_route = Route(case['target_path'], rows[0]['target'])
    # Future-route intersection is computed from the declared target path, not
    # controller warnings, predictions, actual success, or the frozen clearance_time.
    future_blocking = [route.occupied(dict(p, ex=rows[0]['target']['ex'], ey=rows[0]['target']['ey'])) for p in target_route.points]
    last_target_conflict_s = max((s for s, b in zip(target_route.arcs, future_blocking) if b), default=None)
    stops = []
    for obj in stop_objects:
        d, s, _ = route.projection(obj)
        if d <= rows[0]['ego']['ey']+obj['width']/2: stops.append(dict(obj, route_s=s, distance_m=d))
    road_by = {r['frame']: r for r in road}; states = []; reasons = []; seen_occupied = False; contacted = False; occupied_flags = []
    for i, row in enumerate(rows):
        e, t = row['ego'], row['target']; egos = row['ego_s']
        occupied = abs(e['z']-t['z']) <= e['ez']+t['ez'] and route.occupied(t, egos-e['ex'])
        occupied_flags.append(occupied); seen_occupied = seen_occupied or occupied
        contact = row.get('sampled_obb_overlap', False) or row.get('_native_contact', False)
        contacted = contacted or contact
        has_road = row['frame'] in road_by and road_by[row['frame']]['all_sampled_points_driving']
        nearby_stop = any(egos-e['ex']-1. <= obj['route_s'] <= egos+e['ex']+5. for obj in stops)
        if contacted: state, reason = 'UNKNOWN', 'CONTACT_OR_POSTCONTACT'
        elif not has_road: state, reason = 'UNKNOWN', 'ROAD_FOOTPRINT_UNVERIFIED'
        elif route.arcs[-1]-egos < e['ex']+PROBE_SPEED*PROBE_HORIZON:
            state, reason = 'UNKNOWN', 'DECLARED_GOAL_OR_REFERENCE_ACTION_END'
        elif qualification.get('signal_policy') == 'UNCHANGED' and road_by[row['frame']]['center'].get('junction'):
            state, reason = 'UNKNOWN', 'JUNCTION_SIGNAL_STATE_UNRECORDED'
        elif i and not contiguous(rows[i-1], row): state, reason = 'UNKNOWN', 'FRAME_GAP'
        elif nearby_stop: state, reason = 'UNKNOWN', 'MAPPED_STOP_OBLIGATION_VICINITY'
        elif case['family'] == 'CUT':
            probe_row = dict(row, _merge_s=case['conflict_target_s']); free = following_probe_clear(route, probe_row)
            state, reason = ('FREE', 'FIXED_SLOW_FOLLOWING_PROBE') if free is True else ('BLOCKED', 'FIXED_SLOW_FOLLOWING_PROBE_OVERLAP') if free is False else ('UNKNOWN', 'MERGE_NOT_ESTABLISHED')
        elif occupied: state, reason = 'BLOCKED', 'TARGET_OCCUPIES_REMAINING_DECLARED_ROUTE'
        else:
            past_target_conflict = last_target_conflict_s is not None and row['target_s'] > last_target_conflict_s+rows[0]['target']['ex']
            # Going past all conflict stations is a sufficient non-return condition
            # under the prescribed one-way target path. Pre-entry waiting stays unknown.
            past_ego_conflict = not route.occupied(t, egos-e['ex']) and seen_occupied and past_target_conflict
            state, reason = ('FREE', 'TARGET_PAST_LAST_DECLARED_PATH_CONFLICT') if past_ego_conflict else ('UNKNOWN', 'PREENTRY_OR_FUTURE_PATH_NOT_CLEARED')
        states.append(state); reasons.append(reason)
    # FREE must be stable for0.5s; shorter candidate windows remain unknown.
    free_windows = stable_segments(rows, states)
    keep = {i for lo, hi in free_windows for i in range(lo, hi+1)}
    for i in range(len(states)):
        if states[i] == 'FREE' and i not in keep: states[i] = 'UNKNOWN'; reasons[i] = 'FREE_CONFIRMATION_INCOMPLETE'
    intervals = []
    for i, row in enumerate(rows):
        if intervals and intervals[-1]['state'] == states[i] and intervals[-1]['reason'] == reasons[i] and contiguous(rows[i-1], row):
            intervals[-1].update(end_frame=row['frame'], end_t=row['t'])
        else: intervals.append(dict(start_frame=row['frame'], end_frame=row['frame'], start_t=row['t'], end_t=row['t'], state=states[i], reason=reasons[i]))
    known_s = free_s = blocked_s = unknown_s = stop_free = stopped_unknown = 0.
    for i, (a, b) in enumerate(zip(rows, rows[1:])):
        dt = b['t']-a['t']
        if not contiguous(a, b): unknown_s += max(dt, 0.); continue
        state = states[i] if states[i] == states[i+1] else 'UNKNOWN'
        if state == 'FREE':
            free_s += dt; known_s += dt
            if a['ego']['speed'] < .1: stop_free += dt
        elif state == 'BLOCKED': blocked_s += dt; known_s += dt
        else:
            unknown_s += dt
            if a['ego']['speed'] < .1: stopped_unknown += dt
    recovery = []; initially_free = 0; no_stop = 0
    for lo, hi in free_windows:
        prior_blocked = any(s == 'BLOCKED' for s in states[:lo])
        prior = [r for r in rows[:lo+1] if rows[lo]['t']-r['t'] <= CONFIRM+1e-5]
        stopped = len(prior) >= 2 and prior[-1]['t']-prior[0]['t'] >= CONFIRM-1e-5 and all(r['ego']['speed'] < .1 for r in prior) and all(contiguous(a, b) for a, b in zip(prior, prior[1:]))
        if not prior_blocked: initially_free += 1; continue
        if not stopped: no_stop += 1; continue
        ri = resume_index(rows, lo, hi)
        recovery.append(dict(t_clear=rows[lo]['t'], t_resume=None if ri is None else rows[ri]['t'],
            delay_s=None if ri is None else rows[ri]['t']-rows[lo]['t'], right_censored=ri is None,
            observation_window_s=rows[hi]['t']-rows[lo]['t'], censor_reason=None if ri is not None else 'FREE_WINDOW_ENDED_OR_OBSTRUCTION_OR_UNKNOWN'))
    # Also retain stalls that begin AFTER the first clear moment. They do not
    # qualify for the original stopped-at-clear recovery denominator, but must
    # not disappear from liveness evaluation (notably long-delay ghost stalls).
    free_stops = []
    for lo, hi in free_windows:
        i = lo
        while i <= hi:
            if rows[i]['ego']['speed'] >= .1:
                i += 1; continue
            start = i
            while i+1 <= hi and rows[i+1]['ego']['speed'] < .1 and contiguous(rows[i], rows[i+1]): i += 1
            if rows[i]['t']-rows[start]['t'] >= CONFIRM-1e-5:
                ri = resume_index(rows, start, hi)
                free_stops.append(dict(stop_started_t=rows[start]['t'], free_window_started_t=rows[lo]['t'],
                    late_stop_after_clear=rows[start]['t'] > rows[lo]['t']+1e-5,
                    t_resume=None if ri is None else rows[ri]['t'], right_censored=ri is None,
                    stop_to_progress_s=None if ri is None else rows[ri]['t']-rows[start]['t'],
                    scope='Stable stops anywhere inside confirmed FREE; separate from stopped-at-t_clear recovery'))
            i += 1
    releases = []
    for i in release_episodes(rows):
        known = states[i] != 'UNKNOWN' and not any(x.get('sampled_obb_overlap') for x in rows[:i+1])
        overlap = reference_release_overlap(route, rows[i]) if known else None
        releases.append(dict(frame=rows[i]['frame'], t=rows[i]['t'], label_state=states[i], reference_overlap=overlap))
    duration = rows[-1]['t']-rows[0]['t']; known_release = [r for r in releases if r['reference_overlap'] is not None]
    return dict(version=VERSION, scope='Conditional declared-route engineering labels; no global legality or continuous/swept proof',
        family=case['family'], availability_kind='FIXED_0P8MPS_1S_FOLLOWING_PROBE' if case['family'] == 'CUT' else 'FULL_REMAINING_ROUTE_POST_TARGET_CLEARANCE',
        legal_global_proof=False, reference_rule_post_outcome=True, intervals=intervals,
        event_exposure_s=duration, known_label_s=known_s, free_s=free_s, blocked_s=blocked_s, unknown_s=unknown_s,
        coverage=known_s/duration if duration > 0 else 0.,
        conditional_clear_route_stopping_s=stop_free if free_s > 0 else None,
        stopping_with_unknown_availability_s=stopped_unknown,
        recovery_episodes=recovery, free_interval_stop_episodes=free_stops,
        initial_free_windows_excluded=initially_free, free_without_stable_stop_excluded=no_stop,
        reference_release_events=releases, reference_release_known=len(known_release),
        reference_dangerous_releases=sum(r['reference_overlap'] for r in known_release),
        reference_release_unknown=len(releases)-len(known_release),
        target_first_occupied_t=next((r['t'] for r, b in zip(rows, occupied_flags) if b), None),
        target_last_occupied_t=next((r['t'] for r, b in reversed(list(zip(rows, occupied_flags))) if b), None),
        map_stop_objects_on_route=stops,
        collision_outcome_retained=endpoint['collision'])


def calibration_label(evidence):
    original = evidence.get('original', {})
    label = original.get('physical_class')
    if label == 'NONCONTACT_CONTROL': return 'REFERENCE_NEGATIVE'
    if label == 'COAST_CONTACT_WITH_INFORMATION_CONFIRMED_PRIVILEGED_REFERENCE': return 'REFERENCE_POSITIVE'
    coast = evidence.get('coast_physics', [])
    if coast and all(r.get('execution_complete') and not r.get('errors') and (r.get('collision_callbacks') or r.get('sampled_overlap_frames')) for r in coast): return 'REFERENCE_POSITIVE'
    physical = evidence.get('physical', {})
    families = physical.get('families', [])
    if families and all(f.get('physical_repeat_qualified') and f.get('pairs') and all(p.get('label') == 'COAST_CONTACT_AND_CLEAN_PRIVILEGED_REFERENCE' for p in f['pairs']) for f in families): return 'REFERENCE_POSITIVE'
    return 'UNKNOWN'


def risk_event(scene, timing, controls, case, reference_label, method, last_occupied_t=None):
    if method == 'M0': return dict(status='DISABLED_METHOD_NOT_A_RISK_MONITOR', reference_label=reference_label)
    rows = [r for r in scene if not r.get('staging') and r.get('active')]
    by = {r['frame']: r for r in rows}; step_frame = {}
    for r in controls:
        if r.get('computed_provider') == 'METHOD': step_frame.setdefault(r['step'], r['frame'])
    observations = []; warnings = []
    for record in timing:
        if record.get('state') != 'INFERENCE_COMPLETED': continue
        row = by.get(step_frame.get(record.get('step')))
        if row is None or last_occupied_t is not None and row['t'] > last_occupied_t+CONFIRM: continue
        levels = record.get('risk_levels')
        if not isinstance(levels, list) or not levels: continue
        observations.append(row['t'])
        if any(level >= 1 for level in levels): warnings.append(row['t'])
    crossed = next((r for r in rows if r['target_s'] >= case['conflict_target_s']), None)
    event_warning = min(warnings) if warnings else None
    return dict(status='SCENE_LEVEL_FIXED_NATIVE_WARNING_THRESHOLD', reference_label=reference_label,
        observations=len(observations), any_event_warning=bool(warnings) if observations else None,
        native_level_threshold=1, target_attribution='UNRESOLVED; any scene-level risk warning',
        first_warning_t=event_warning, target_reference_station_t=None if crossed is None else crossed['t'],
        target_station_warning_lead_s=None if crossed is None or event_warning is None else crossed['t']-event_warning,
        lead_scope='Actual target crossing frozen conflict station; not no-avoidance collision lead',
        fixed_false_alarm_budget_claim=False,
        truth_scope='Frozen repeated no-avoidance reference contact/noncontact; not LOW=negative, not factual closed-loop hazard truth')
