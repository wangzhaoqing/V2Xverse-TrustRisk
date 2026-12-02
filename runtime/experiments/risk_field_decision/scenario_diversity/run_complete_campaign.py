"""Validate complete interaction coverage and the L0 servo, then continue all types."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import hashlib

import run_pairs
from run_pairs import HERE,ROOT,save

BASE=ROOT/'results/scenario_diversity_20261128'
FULL=BASE/'complete_interaction'


def metrics(folder):
    result=json.loads((folder/'result.json').read_text())
    audit=folder/'M2_C0_speed_audit.jsonl'
    speeds=[json.loads(line) for line in audit.open()] if audit.exists() else []
    hard=sum(row['decision']['level']==0 and row['returned_control']['brake']>=.9 for row in speeds)
    import numpy as np
    l0=[row for row in speeds if row['decision']['level']==0]
    acceleration=[(b['ego_speed']-a['ego_speed'])/((b['step']-a['step'])*.05)
        for a,b in zip(speeds,speeds[1:]) if b['step']>a['step']]
    errors=[abs(row['ego_speed']-row['command_speed_mps']) for row in l0]
    smoothness=dict(l0_decisions=len(l0),l0_full_brake_fraction=hard/max(1,len(l0)),
        l0_speed_error_mae_mps=float(np.mean(errors)) if errors else None,
        acceleration_abs_p95_mps2=float(np.percentile(np.abs(acceleration),95)) if acceleration else None,
        harsh_deceleration_samples=sum(a < -3. for a in acceleration),
        stopped_seconds=result.get('stopped_seconds'),sampling_note='Decision-sampled speed differences; dt from native step at20Hz')
    return dict(safe_complete_interaction=result.get('safe_complete_interaction',False),
        zero_collision=result.get('zero_collision',False),native_status=result.get('native_status','NO_NATIVE_TERMINAL'),
        l0_full_brake_decisions=hard,smoothness=smoothness,seconds=result.get('observed_seconds'))


def run(path,smooth):
    command=[sys.executable,'-u',str(HERE/'run_pairs.py'),'--campaign-dir',str(path),'--complete-interaction']
    if smooth:command.append('--smooth-l0')
    with (path/'campaign.log').open('a') as log:
        return subprocess.call(command,cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT)


def finish_old_queue():
    service='v2xverse-all-types-paired-20261128'
    try:
        pid=int(subprocess.check_output(['systemctl','--user','show',service,'-p','MainPID','--value']))
    except (ValueError,subprocess.CalledProcessError):pid=0
    if not pid:return
    old=BASE/'paired'
    current=json.loads((old/'state.json').read_text())
    # Stop only the supervisor. Its in-flight native evaluator finishes normally.
    os.kill(pid,signal.SIGSTOP)
    save(FULL/'state.json',dict(stage='FINISHING_CURRENT_NATIVE_TRIAL',previous=current))
    children=Path('/proc/{}/task/{}/children'.format(pid,pid))
    while children.exists():
        active=[]
        for child in children.read_text().split():
            stat=Path('/proc')/child/'stat'
            if stat.exists() and stat.read_text().rsplit(')',1)[1].split()[0]!='Z':active.append(child)
        if not active:break
        time.sleep(3)
    folder=Path(current.get('folder','/nonexistent'))
    if folder.exists() and not (folder/'result.json').exists():
        result=dict(run_pairs.measure(folder),case=current['case'],kind=current['case'].split('_',1)[1],
            method=current['method'],returncode=None,recovered_after_normal_child_exit=True,
            scope='Original trial preserved; supervisor checkpointed for evaluation-protocol correction')
        save(folder/'result.json',result)
    run_pairs.report(json.loads((old/'plan.json').read_text()))
    save(old/'state.json',dict(stage='SUPERSEDED_PARTIAL_PROTOCOL',planned_trials=42,
        measured_trials=json.loads((old/'report.json').read_text())['measured_trials'],
        reason='Route completion was not interaction completion; original evidence retained',replacement=str(FULL)))
    os.kill(pid,signal.SIGKILL)
    subprocess.call(['systemctl','--user','stop',service])


def main():
    FULL.mkdir(exist_ok=True)
    plan=json.loads((HERE/'complete_plan.json').read_text())
    revision=hashlib.sha256((HERE/'complete_plan.json').read_bytes()).hexdigest()[:8]
    save(FULL/'plan.json',plan)
    finish_old_queue()
    pilots={}
    for label,smooth in (('stock',False),('smooth',True)):
        folder=BASE/'flow_pilot'/(label+'_'+revision);folder.mkdir(parents=True,exist_ok=True)
        save(folder/'plan.json',[plan[0]])
        save(FULL/'state.json',dict(stage='COMPLETE_INTERACTION_AND_SPEED_PILOT',variant=label,pilot=str(folder),planned_full_trials=42))
        if run(folder,smooth)!=0:
            save(FULL/'state.json',dict(stage='PILOT_EXECUTION_FAILURE',variant=label));return
        pilots[label]={method:metrics(folder/plan[0]['case']/method/'attempt_1') for method in ('M2','P26')}
    accepted=all(pilots['smooth'][method]['safe_complete_interaction'] and pilots['smooth'][method]['zero_collision']
        and pilots['smooth'][method]['l0_full_brake_decisions']<=pilots['stock'][method]['l0_full_brake_decisions']
        and pilots['smooth'][method]['seconds'] is not None and pilots['stock'][method]['seconds'] is not None
        and pilots['smooth'][method]['seconds']<=1.2*pilots['stock'][method]['seconds']+2.
        for method in ('M2','P26'))
    save(FULL/'flow_pilot_comparison.json',dict(smooth_selected=accepted,results=pilots,
        criterion='Zero collision, verified complete interaction, no increase in L0 full-brake decisions, bounded trip-time regression'))
    selected='smooth' if accepted else 'stock'
    if not all(pilots[selected][method]['safe_complete_interaction'] for method in ('M2','P26')):
        save(FULL/'state.json',dict(stage='PILOT_INTERACTION_NOT_VERIFIED',results=pilots,
            reason='Preserve failed pilot evidence; repair actual interaction before launching all types'))
        return
    chosen=BASE/'flow_pilot'/(('smooth' if accepted else 'stock')+'_'+revision)
    for method in ('M2','P26'):
        parent=FULL/plan[0]['case']/method;parent.mkdir(parents=True,exist_ok=True)
        target=parent/'attempt_1'
        if not target.exists():target.symlink_to(chosen/plan[0]['case']/method/'attempt_1',target_is_directory=True)
    run(FULL,accepted)


if __name__=='__main__':main()
