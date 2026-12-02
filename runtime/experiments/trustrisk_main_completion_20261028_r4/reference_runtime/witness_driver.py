"""Live-information-gated privileged reference; not M0/M1/M2/O_CV."""
import json
from pathlib import Path
from motion import Follower
from ego_tracking import EgoFollower
from information_gate import Gate, ObservationReader, VERSION
from qualification import reference_action
from cut_reference import tail_anchor, continued_progress


class Driver:
    def __init__(self, case, settings=None):
        settings=json.loads((Path(__file__).parent/'REFERENCE_MODE.json').read_text()) if settings is None else settings;self.mode=settings['mode']
        self.delay=float(settings.get('extra_response_delay_s',0.));self.hazard_clock=None
        if self.mode not in ('COAST','REFERENCE'):raise ValueError('Unknown reference mode')
        self.case = case
        tracking_path=case['ego_path']
        tail=case.get('reference_tracking_tail')
        if tail:
            if case['family']!='GHO' or tail.get('original_path')!=tracking_path or not tail.get('reference_only') or tail.get('native_scoring_changed') is not False:
                raise ValueError('Invalid reference-only endpoint continuation')
            tracking_path=tracking_path+tail['points']
        self.follower = (EgoFollower if case['family']=='RTV' else Follower)(tracking_path)
        self.projector = Follower(case['ego_path'])
        self.anchor = tail_anchor(case) if case['family']=='CUT' else None
        self.gate = Gate()

    def command(self, row, observation=None):
        gate = self.gate.advance(row, observation)
        speed = self.case['ego_speed_mps']
        turn = self.case.get('turn_range_s')
        if turn and turn[0] <= row['ego_s'] <= turn[1]:
            speed = self.case.get('turn_speed_mps', speed)
        brake = row['staging']
        used = self.mode=='REFERENCE' and gate['open'] and not row['staging']
        rule = 'FIXED_COAST_BEFORE_CURRENT_INFORMATION'
        if used:
            current = dict(row)
            if self.case['family']=='CUT':
                # Start from a full-path projection at first availability. The
                # reference must not track the target before permission opens.
                self.projector.index=min(range(len(self.case['ego_path'])-1),key=lambda i:
                    (self.case['ego_path'][i]['x']-row['target']['x'])**2+
                    (self.case['ego_path'][i]['y']-row['target']['y'])**2)
            station, _ = self.projector.locate(row['target'])
            if self.anchor:station = continued_progress(self.anchor, row['target_s'], station)
            current['target_on_ego_s'] = station
            speed, hold, rule = reference_action(self.case, current)
            nominal=self.case.get('turn_speed_mps',self.case['ego_speed_mps']) if turn and turn[0]<=row['ego_s']<=turn[1] else self.case['ego_speed_mps']
            hazard=hold or (self.case['family']=='CUT' and speed<=nominal-.25)
            if self.delay and hazard and self.hazard_clock is None:self.hazard_clock=dict(frame=row['frame'],elapsed=row['elapsed'])
            delayed=self.delay and self.hazard_clock is not None and row['elapsed']<self.hazard_clock['elapsed']+self.delay-1e-6
            if delayed:speed=nominal;hold=False;rule='DECLARED_NOMINAL_DURING_RESPONSE_DELAY'
            brake = brake or hold
        command, _, _, done = self.follower.command(row['ego'], speed, brake)
        return command, dict(gate=gate, speed_command=speed, path_end=done,
                             reference_target_input_used=used, reference_rule=rule,
                             extra_response_delay_s=self.delay,hazard_clock=self.hazard_clock,
                             latency_phase=('DELAY' if self.hazard_clock and row['elapsed']<self.hazard_clock['elapsed']+self.delay-1e-6 else 'AFTER_DELAY' if self.hazard_clock else 'NO_HAZARD_CLOCK'))


def return_controls(agent, nominal, provider):
    import carla
    from reference_surface import capture
    scene=agent._gho_scene;snap=scene.world.get_snapshot();row=scene.last_row
    if not hasattr(agent,'_input_witness_driver'):
        agent._input_witness_driver=Driver(scene.case)
        agent._reference_reader=ObservationReader(scene.folder/(scene.prefix+'_perception.jsonl'))
    if row is None:
        command=dict(throttle=0.,brake=1.,steer=0.)
        info=dict(gate=None,speed_command=0.,path_end=False,reference_target_input_used=False,reference_rule='BOOTSTRAP')
    else:
        if row['frame']!=snap.frame:raise RuntimeError('Stale reference scene row')
        command,info=agent._input_witness_driver.command(row,agent._reference_reader.current(provider))
        if scene.ticks % 4 == 0 or (info['gate']['opened'] and info['gate']['opened']['frame']==row['frame']):
            capture(scene,row)
    controls=[carla.VehicleControl(**command)]
    def pack(c):return None if c is None else dict(throttle=float(c.throttle),brake=float(c.brake),steer=float(c.steer),reverse=bool(c.reverse))
    record=dict(frame=snap.frame,step=agent.step,provider=provider,method='B_PHY',driver=VERSION,
        returned_controls=[pack(c) for c in controls],computed_but_unapplied_controls=[pack(c) for c in nominal],
        unchanged_method_object=False,audit_driver_override=True,scenario_risk_override=False,
        target_input_used=info['reference_target_input_used'],gt_identity_used_for_gate_association=row is not None,
        scope='Current fusion-output timing plus privileged identity/geometry reference; not a deployed method',**info)
    with (scene.folder/(scene.prefix+'_applied_control.jsonl')).open('a') as stream:
        stream.write(json.dumps(record,allow_nan=False)+'\n')
    agent.infer.prev_control=controls
    return controls
