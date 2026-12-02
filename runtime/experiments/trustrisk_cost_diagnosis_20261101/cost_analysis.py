"""Aggregate exclusive costs without summing overlapping cumulative costs."""
import collections
from artifact_io import rows
from timing_review import select_samples

def analyse(folder,prefix='M2_C0'):
    timed=rows(folder/(prefix+'_decision_timing.jsonl'))
    if not timed or any(r.get('instrumentation')!='CPROFILE_DIAGNOSTIC_NOT_LATENCY_BENCHMARK' for r in timed):raise ValueError('Expected explicitly marked diagnostic capture')
    selected,coverage=select_samples(timed,rows(folder/(prefix+'_applied_control.jsonl')),rows(folder/(prefix+'_scene.jsonl')),rows(folder/(prefix+'_timing.jsonl')))
    steps={r['context']['step'] for r in selected};profiles=rows(folder/(prefix+'_call_profile.jsonl'))
    by={r['context']['step']:r for r in profiles}
    if len(by)!=len(profiles) or set(by)!={r['context']['step'] for r in timed}:raise ValueError('Profiler/timer full coverage differs')
    functions=collections.defaultdict(lambda:dict(calls=0,self_ms=0.,cumulative_ms=0.));groups=collections.defaultdict(float)
    for step in steps:
        record=by[step]
        if record['status']!='RETURNED':raise ValueError('Profiled decision exception')
        for e in record['entries']:
            k=(e['filename'],e['line'],e['function']);v=functions[k]
            for metric in ['calls','self_ms','cumulative_ms']:v[metric]+=e[metric]
            name=e['function'];filename=e['filename']
            if filename=='<builtin>' and any(s in name for s in ['get_map','get_waypoint','get_world','get_transform','get_velocity']):category='CARLA_BUILTIN_CALLS'
            elif filename=='<builtin>' and any(s in name for s in ['write','open','flush','close']):category='BUILTIN_FILE_IO'
            elif 'recovery_candidate.py' in filename:category='RECOVERY_ADAPTER_PYTHON_SELF'
            elif 'road_policy.py' in filename:category='ROAD_POLICY_PYTHON_SELF'
            elif 'multilevel_decision.py' in filename:category='DECISION_PYTHON_SELF'
            else:category='OTHER_SELF'
            groups[category]+=e['self_ms']
    data=[dict(filename=k[0],line=k[1],function=k[2],**v) for k,v in functions.items()]
    return dict(active_calls=len(steps),coverage=coverage,top_self=sorted(data,key=lambda v:v['self_ms'],reverse=True)[:50],
        top_cumulative=sorted(data,key=lambda v:v['cumulative_ms'],reverse=True)[:50],exclusive_groups_ms=dict(groups),
        scope='Diagnostic profiled calls only, category heuristic plus raw function names. Do not sum cumulative costs or substitute for unprofiled P95.')
