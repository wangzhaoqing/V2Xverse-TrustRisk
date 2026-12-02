"""Run explicit interaction configurations on the dedicated project simulator."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT/'results/scenario_diversity_20261128'
PORT = 31200


def save(path, value):
    draft = path.with_suffix('.tmp')
    draft.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    draft.replace(path)


def main():
    import carla
    OUT.mkdir(exist_ok=True)
    jobs = json.loads((HERE/'prepared_manifest.json').read_text())
    retry = '--retry-activation' in sys.argv
    junction_retry = '--retry-junctions' in sys.argv
    hud_check = '--hud-check' in sys.argv
    report_path = OUT/('junction_retry_report.json' if junction_retry else
                       'activation_retry_report.json' if retry else 'report.json')
    if retry:
        retry_classes = {'CutIn','ManeuverOppositeDirection','StationaryObjectCrossing',
                         'DynamicObjectCrossing','ConstructionSetupCrossing'}
        jobs = [row for row in jobs if next(
            Path(name).parent.name.split('_',1)[1] for name in row['files'] if name.endswith('/scenario.yaml')
        ) in retry_classes]
    if junction_retry:
        kinds = {'NoSignalJunctionCrossing','OppositeVehicleRunningRedLight',
                 'SignalizedJunctionLeftTurn','SignalizedJunctionRightTurn'}
        jobs = [row for row in jobs if any(
            Path(name).parent.name.split('_',1)[1] in kinds for name in row['files'])]
    if hud_check:
        jobs = [row for row in jobs if any('Scenario7_OppositeVehicleRunningRedLight/' in name
            for name in row['files'])][:1]
        report_path = OUT/'hud_check_report.json'
    jobs.sort(key=lambda row: (row['family'] not in ('Scenario6','Scenario2','Scenario10'),row['family']))
    client = carla.Client('127.0.0.1',PORT)
    print('Connecting native scenario queue to port',PORT,flush=True)
    client.set_timeout(20)
    deadline = time.monotonic()+180
    while True:
        try:
            client.get_world()
            break
        except RuntimeError:
            if time.monotonic()>deadline:
                raise
            time.sleep(3)
    results = []
    for job in jobs:
        cfg = next(HERE/name for name in job['files'] if name.endswith('/scenario.yaml'))
        name = cfg.parent.name
        folder = OUT/name
        if hud_check:
            attempts = list(folder.glob('hud_attempt_*'))
            folder = folder/('hud_attempt_'+str(max([int(p.name.rsplit('_',1)[1])
                for p in attempts]+[0])+1))
            folder.parent.mkdir(exist_ok=True)
        if retry or junction_retry:
            prefix = 'junction_attempt_' if junction_retry else 'activation_attempt_'
            attempts = sorted(folder.glob(prefix+'*'))
            finished = [p for p in attempts if (p/'native_receipt.json').exists()
                        and json.loads((p/'native_receipt.json').read_text()).get('native_records')]
            if finished:
                results.append(json.loads((finished[-1]/'native_receipt.json').read_text()))
                continue
            attempt = max([int(p.name.rsplit('_',1)[1]) for p in attempts]+[1])+1
            folder = folder/(prefix+str(attempt))
            folder.parent.mkdir(exist_ok=True)
        folder.mkdir(exist_ok=True)
        receipt_path = folder/'native_receipt.json'
        if receipt_path.exists():
            results.append(json.loads(receipt_path.read_text()))
            continue
        print('Loading Town05 for',name,flush=True)
        client.load_world('Town05')
        script = (ROOT/'scripts/eval_driving_e2e.sh').read_text()
        replacements = {
            'export ROUTES=': str(cfg.parent/'route.xml'),
            'export SCENARIOS=': str(cfg.parent/'scenarios.json'),
            'export SCENARIOS_PARAMETER=': str(cfg),
            'export RESULT_ROOT=': str(folder/'native_results'),
        }
        for prefix,value in replacements.items():
            lines = script.splitlines()
            assert sum(line.startswith(prefix) for line in lines)==1
            script = '\n'.join(prefix+value if line.startswith(prefix) else line for line in lines)+'\n'
        script = script.replace('python '+'$'+'{LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator_parameter.py',
            sys.executable+' -u '+str(HERE/'native_entry.py'))
        script = script.replace('export TEAM_AGENT=simulation/leaderboard/team_code/pnp_agent_e2e.py',
            'export TEAM_AGENT='+str(HERE/'hud_agent.py'))
        entry = folder/'evaluate.sh'
        entry.write_text(script)
        (folder/'carla_recording').mkdir(exist_ok=True)
        environment = dict(os.environ,CUDA_VISIBLE_DEVICES='0',FAST_EVAL='1',CUDA_LAUNCH_BLOCKING='0',
            OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
            PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH'],
            TRUSTRISK_ENABLED='1',TRUSTRISK_MODE='perception',TRUSTRISK_EXECUTION_TRACE='1',
            RECORD_PATH=str(folder/'carla_recording'),DIVERSITY_TRIAL=str(folder))
        save(OUT/'state.json',dict(stage='RUNNING',method='M2',case=name,port=PORT,folder=str(folder),
            planned=len(jobs),measured=len(results),updated_at=time.time()))
        with (folder/'evaluator.log').open('a') as log:
            code = subprocess.run(['bash',str(ROOT/'scripts/with_legacy_paths.sh'),'bash',str(entry),
                job['route_id'],str(PORT),'diversity_'+name,'0','codriving_local_8_10',''],
                cwd=str(ROOT),env=environment,stdout=log,stderr=subprocess.STDOUT).returncode
        evidence = sorted((folder/'native_results').rglob('results.json'))
        terminal = [record for path in evidence
                    for record in json.loads(path.read_text()).get('_checkpoint',{}).get('records',[])]
        result = dict(case=name,method='M2',returncode=code,native_records=terminal,
            scenario_instantiation=json.loads((folder/'scenario_instantiation.json').read_text())
                if (folder/'scenario_instantiation.json').exists() else None)
        save(receipt_path,result)
        results.append(result)
        save(report_path,dict(planned=len(jobs),measured=len(results),results=results))
        print(name,code,flush=True)
    save(OUT/'state.json',dict(stage='NATIVE_PREFLIGHT_COMPLETE',measured=len(results),planned=len(jobs)))


if __name__=='__main__':
    main()
