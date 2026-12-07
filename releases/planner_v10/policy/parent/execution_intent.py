"""Distinguish certified full-brake waiting from executable motion search.

Never modify a command, speed, level, trajectory, or safety certificate.
Use the same prepared command that the installed execution certificate uses.
All waiting candidates remain available after both movement families fail.
"""
from pathlib import Path
import shutil

CONTRACT='prepared_command_domain_partition_v2'

# These are candidate-specific geometry validation failures from the unchanged
# execution controller. Unexpected configuration/runtime errors still propagate.
GEOMETRY_FAILURES=frozenset((
    'finite dense Nx2 spatial geometry required',
    'spatial geometry has insufficient support',
    'spatial geometry must be dense, with gaps at most one metre',
    'spatial geometry support shorter than .25 m',
))


def split(session, ranked, rows):
    motion=[];waiting=[]
    for item in ranked:
        _,index,candidate,_=item
        try:
            control=session.prepared_control(candidate)
        except ValueError as error:
            if str(error) not in GEOMETRY_FAILURES:raise
            rows[index].update(gate='control_geometry_rejected',
                execution_intent=dict(contract=CONTRACT,kind='not_executable',
                    reason=str(error),target_speed_mps=float(candidate.command_speed)))
            continue
        if control.get('kind')!='prepared_L2_GEOMETRIC_ACCEL_V2':
            raise ValueError('Motion intent requires the installed L2 command')
        command=control['result']
        wait=command['throttle']==0. and command['brake']==1.
        rows[index]['execution_intent']=dict(contract=CONTRACT,
            kind='full_brake_wait' if wait else 'motion_or_controlled_deceleration',
            step=control['request']['step'],target_speed_mps=float(candidate.command_speed),
            throttle=command['throttle'],brake=command['brake'],steer=command['steer'])
        (waiting if wait else motion).append(item)
    return motion,waiting


def stage(folder):
    package=Path(folder)/'l2_field';target=package/'risk_planner.py'
    source=target.read_text()
    def replace(old,new):
        nonlocal source
        if source.count(old)!=1:raise ValueError('Unrecognized motion-search anchor')
        source=source.replace(old,new)
    replace('            rows=[]\n            original_pool=pool',
        "            from .execution_intent import split, CONTRACT as INTENT_CONTRACT\n"
        "            rows=[];deferred_waiting=[]\n"
        "            data['execution_intent_search']=dict(contract=INTENT_CONTRACT,waiting_candidates=0,selection=None)\n"
        '            original_pool=pool')
    replace('                chosen=self.select_moving(field,actor,ranked,rows,data)',
        "                motion_ranked,waiting_ranked=split(self,ranked,rows)\n"
        "                deferred_waiting.extend(waiting_ranked)\n"
        "                data['execution_intent_search']['waiting_candidates']=len(deferred_waiting)\n"
        '                chosen=self.select_moving(field,actor,motion_ranked,rows,data)')
    replace('            if chosen is not None:\n                index,candidate,shift=chosen',
        "            if chosen is None and deferred_waiting:\n"
        "                chosen=self.select_moving(field,actor,deferred_waiting,rows,data)\n"
        "                data['execution_intent_search']['selection']='certified_wait' if chosen is not None else 'no_certified_action'\n"
        "            else:\n"
        "                data['execution_intent_search']['selection']='certified_motion' if chosen is not None else 'no_certified_action'\n"
        '            if chosen is not None:\n                index,candidate,shift=chosen')
    compile(source,str(target),'exec');target.write_text(source)
    shutil.copyfile(str(Path(__file__)),str(package/'execution_intent.py'))
