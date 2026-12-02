"""Continuously audit the independent temporal-state candidate against baseline."""
import json
from pathlib import Path
import time

from run_pairs import ROOT, save
from summarize_levels import summarize

BASE=ROOT/'results/scenario_diversity_20261128'
OUT=BASE/'level_persistence_20261128'
FIELDS=('route_sha256','scenario_sha256','parameters_sha256','navigation_sha256',
        'rsu','condition','seed','policy_hashes')


def audit():
    plan=json.loads((OUT/'plan.json').read_text())
    rows=[]
    for job in plan:
        before=BASE/'complete_interaction'/job['case']/'P26/attempt_1'
        after=OUT/job['case']/'P26/attempt_1'
        baseline=summarize(before);candidate=summarize(after)
        identities=None
        if all((p/'pair_identity.json').exists() for p in (before,after)):
            a,b=[json.loads((p/'pair_identity.json').read_text()) for p in (before,after)]
            identities={key:a.get(key)==b.get(key) for key in FIELDS}
        finished=(after/'result.json').exists()
        options_path=after/'runtime_options.json'
        options=json.loads(options_path.read_text()) if options_path.exists() else {}
        temporal_installed=bool(options.get('level_persistence') and candidate['temporal_decision_count']>0)
        candidate_safe=bool(finished and candidate['collision_count']==0
                            and candidate['safe_complete_interaction'])
        rows.append(dict(case=job['case'],baseline=baseline,candidate=candidate,
            paired_identity=identities,finished=finished,
            temporal_installed=temporal_installed,
            safe_complete_interaction=candidate_safe,
            no_safety_regression=bool(finished and candidate['collision_count']==0
                and (not baseline['safe_complete_interaction'] or candidate['safe_complete_interaction'])),
            exit_hysteresis_ok=candidate['premature_l2_exit_count']==0))
    finished=all(row['finished'] for row in rows)
    verdict=dict(stage='COMPLETE' if finished else 'RUNNING',planned_trials=len(plan),
        measured_trials=sum(row['finished'] for row in rows),results=rows,
        eligible_for_further_regression=bool(finished and all(
            row['safe_complete_interaction'] and row['exit_hysteresis_ok'] and row['temporal_installed']
            and row['paired_identity'] and all(row['paired_identity'].values()) for row in rows)),
        scope='Two-condition candidate validation only; no full21/historical46 acceptance or general effectiveness claim')
    save(OUT/'comparison.json',verdict)
    return finished


if __name__=='__main__':
    while True:
        if audit():break
        time.sleep(20)
