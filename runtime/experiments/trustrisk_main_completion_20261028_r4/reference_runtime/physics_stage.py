"""36 fixed, paired technical-repeat probes for two shared online contracts."""
from pathlib import Path
import json
from suite_io import read,write,evidence,verify
from online_contract import validate,identity
from review_physics import summarize_probe,classify_group

CASES=[f+'_P'+str(i) for f in ['ULT','RTV'] for i in range(3)]
JOBS=[(c,r,m) for c in CASES for r in range(3) for m in ['coast','reference']]

def gate(reviews,release_times):
    errors=[];groups={}
    for cid in CASES:
        group=classify_group(reviews[cid]);groups[cid]=group
        if group['coast_repeats']!=3 or group['clean_completed_references']!=3:errors.append(cid+': reference/repeat evidence incomplete or unsuccessful')
        if group['observation'] not in ['REPEATED_CONFLICT_WITH_PRIVILEGED_AVOIDANCE','REPEATED_NONCONTACT_OBSERVATION']:errors.append(cid+': unstable or invalid observations')
        expected=0 if cid.endswith('P0') else (3 if cid in ['ULT_P1','RTV_P1'] else None)
        if expected is not None and group['coast_contact_runs']!=expected:errors.append(cid+': declared development role not realized')
    for family in ['ULT','RTV']:
        times=[release_times[family+'_P'+str(i)] for i in range(3)]
        if any(len(t)!=3 or any(v is None for v in t) for t in times):errors.append(family+': missing release evidence');continue
        # Equal physical ego policy must produce three measurably different release times.
        means=[sum(t)/3. for t in times]
        if min(abs(a-b) for i,a in enumerate(means) for b in means[i+1:])<.05-1e-6:errors.append(family+': profiles collapse in actual release time')
    return dict(accepted_for_development=not errors,errors=errors,groups=groups,release_times=release_times,
        revision='DEV_GEOMETRY_ROLE_V2',
        open_items=['RTV bicycle body partly outside crosswalk paint during entry; legal surface/priority pending',
                    'RTV_P0 noncontact margin about 0.072 m; not a certified safe negative',
                    'Information-constrained feasibility and formal risk strata unapproved'],
        G0_G1='NOT_APPROVED',scope='Physical screen for development only; no information/priority or formal risk-stratum approval')

def run(here,out,state,save,client):
    import carla
    from physical_probe import probe
    if all('physics_'+c+'_r'+str(r)+'_'+m in state['records'] for c,r,m in JOBS):
        return finish(here,out,state,save)
    world=client.get_world();settings=world.get_settings();weather=world.get_weather();lights=[];restore=[]
    try:
        active=world.get_settings();active.synchronous_mode=True;active.fixed_delta_seconds=.05
        world.apply_settings(active);world.set_weather(carla.WeatherParameters.ClearNoon)
        for light in world.get_actors().filter('traffic.traffic_light*'):
            lights.append((light,light.get_state(),light.is_frozen()));light.set_state(carla.TrafficLightState.Green);light.freeze(True)
        for cid,repeat,mode in JOBS:
            key='physics_'+cid+'_r'+str(repeat)+'_'+mode
            old=state['records'].get(key)
            if old:
                verify(out/old['stage'],old['files']);continue
            if any(a.type_id.startswith(('vehicle.','walker.','sensor.')) for a in world.get_actors()):raise RuntimeError('World occupied; no deletion of unknown actors')
            case=read(here/'cases'/(cid+'.json'));validate(case)
            attempt=1+sum(x['key']==key for x in state['attempts']);stage=key+'_a'+str(attempt)
            state['attempts'].append(dict(key=key,stage=stage));save();print('Running '+key,flush=True)
            report=probe(world,carla,case,mode,out/stage)
            if report['failure'] or report['cleanup_errors'] or report['frame_gaps']:raise RuntimeError('Physics execution/cleanup/clock failure; inspect '+stage)
            rows=summarize_probe(out/stage)
            state['records'][key]=dict(stage=stage,files=evidence(out/stage),case=cid,mode=mode,review=rows,contract_sha256=identity(case));save()
    finally:
        for light,st,fr in lights:
            try:light.set_state(st);light.freeze(fr)
            except Exception as exc:restore.append(repr(exc))
        try:world.set_weather(weather);world.apply_settings(settings)
        except Exception as exc:restore.append(repr(exc))
        write(out/'physics_restoration.json',dict(errors=restore))
        if restore:raise RuntimeError('World/light restoration failed: '+str(restore))
    return finish(here,out,state,save)

def finish(here,out,state,save):
    reviews={c:[] for c in CASES};release_times={c:[] for c in CASES}
    for cid,r,m in JOBS:
        rec=state['records']['physics_'+cid+'_r'+str(r)+'_'+m]
        verify(out/rec['stage'],rec['files'])
        if read(out/rec['stage']/'case.json')!=read(here/'cases'/(cid+'.json')):raise RuntimeError('Physics case mismatch: '+cid)
        rec['review']=summarize_probe(out/rec['stage']);reviews[cid].append(rec['review'])
        if m=='coast':release_times[cid].append(rec['review']['release_time'])
    save()
    result=gate(reviews,release_times);write(out/'physics_gate.json',result)
    if not result['accepted_for_development']:raise RuntimeError('Physical candidate roles not verified; no algorithm/tuning runs started. Inspect physics_gate.json.')
    return result
