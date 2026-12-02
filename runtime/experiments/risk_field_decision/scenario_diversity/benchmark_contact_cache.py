"""Compare complete original/cached certificates on recorded native inputs."""
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
from contact_cache import install

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'simulation/leaderboard'),str(ROOT)]
SOURCE=ROOT/'results/p26_junction_connector_20261127/policy/l2_field/contact.py'


def load(name):
    spec=importlib.util.spec_from_file_location(name,str(SOURCE))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def main():
    original=load('original_contact_certificate')
    cached=load('cached_contact_certificate');install(cached)
    paths=[ROOT/'results/scenario_diversity_20261128/paired/Scenario3_ConstructionSetupCrossing/P26/attempt_1/field_frames.jsonl',
        ROOT/'results/p26_junction_connector_20261127/cells/R3A_F03/C1/P26_attempt_1/field_frames.jsonl']
    records=[]
    for path in paths:
        count=0
        with path.open() as stream:
            for line in stream:
                row=json.loads(line)
                if not row.get('field_built'):continue
                proposals=[row.get('emergency_candidate',{})]+[c for c in row['candidates'] if 'geometry' in c]
                for item in proposals[:4]:
                    if not all(key in item for key in ('xy','geometry','execution_bounds')):continue
                    candidate=NS(waypoints=np.asarray(item['xy']),path=NS(points=np.asarray(item['geometry'])),
                        execution_bounds=[np.asarray(p) for p in item['execution_bounds']])
                    field=NS(dt=row['dt'],tracks=row['tracks'])
                    started=time.perf_counter();a=original.continuous_contact(field,candidate,row['dt'],row['ego_extent']);plain_s=time.perf_counter()-started
                    started=time.perf_counter();b=cached.continuous_contact(field,candidate,row['dt'],row['ego_extent']);cached_s=time.perf_counter()-started
                    if a!=b:raise AssertionError('Full certificate mismatch at '+str(row['step']))
                    records.append(dict(source=str(path),step=row['step'],path=item['path'],ok=a['ok'],
                        reason=a['reason'],hypotheses=len(row['tracks']),intervals=a['intervals_checked'],
                        original_s=plain_s,cached_s=cached_s,exact_certificate_equal=True))
                count+=1
                if count>=8:break
    result=dict(cases=len(records),all_exactly_equal=bool(records) and all(r['exact_certificate_equal'] for r in records),
        original_s=sum(r['original_s'] for r in records),cached_s=sum(r['cached_s'] for r in records),records=records,
        native_installed=False,scope='Offline equivalence on recorded input samples, not a native full-run certificate')
    target=ROOT/'results/scenario_diversity_20261128/paired/contact_cache_benchmark.json'
    target.write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='records'},flush=True)


if __name__=='__main__':main()
