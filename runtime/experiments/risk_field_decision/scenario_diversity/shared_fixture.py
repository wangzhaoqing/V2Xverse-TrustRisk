"""Stage one explicitly frozen scene-activation revision for either paired arm."""
import hashlib
import json
import shutil
from pathlib import Path

REVISION='PROJECTED_UNREACHABLE_TRIGGER_V1'


def stage_fixture(policy, campaign, folder):
    policy=Path(policy).resolve();campaign=Path(campaign).resolve();folder=Path(folder)
    if policy!=campaign/'fixture_policy':raise ValueError('Fixture must belong to this campaign')
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in policy.glob('*.py')}
    if files!=json.loads((policy/'hashes.json').read_text()):raise ValueError('Frozen fixture identity mismatch')
    protocol_path=policy/'protocol.json'
    protocol=json.loads(protocol_path.read_text()) if protocol_path.is_file() else {}
    revision=protocol.get('revision',REVISION)
    expected={'native_fixture_entry.py','route_activation.py'}
    if revision in ('PROJECTED_TRIGGER_LEGAL_SIGNAL_WAIT_V2','PERSISTENT_STATIC_GEOMETRIC_PASSAGE_V3','VISIBLE_PERSISTENT_PHYSICAL_CLOSURE_V4','VISIBLE_PERSISTENT_ARRIVAL_V5'):
        expected.update({'legal_signal_wait.py','signal_geometry.py'})
        if revision in ('PERSISTENT_STATIC_GEOMETRIC_PASSAGE_V3','VISIBLE_PERSISTENT_PHYSICAL_CLOSURE_V4','VISIBLE_PERSISTENT_ARRIVAL_V5'):
            expected.add('persistent_obstacles.py')
        if revision in ('VISIBLE_PERSISTENT_PHYSICAL_CLOSURE_V4','VISIBLE_PERSISTENT_ARRIVAL_V5'):
            expected.update({'visible_lifecycle.py','interaction_completion.py'})
        if revision=='VISIBLE_PERSISTENT_ARRIVAL_V5':expected.add('arrival_tolerance.py')
    elif revision!=REVISION:raise ValueError('Unknown fixture protocol revision')
    if set(files)!=expected:raise ValueError('Unexpected fixture files')
    destination=folder/'fixture_runtime';destination.mkdir()
    for name in files:shutil.copyfile(str(policy/name),str(destination/name))
    return destination/'native_fixture_entry.py',dict(revision=revision,files=files)
