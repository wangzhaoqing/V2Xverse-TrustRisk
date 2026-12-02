import contextlib
import io
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import sys
import hashlib
import run_reference as runner
from qualification import write,read,evidence


class BatchTests(unittest.TestCase):
    def test_stop_bundle_resume_only_failed_and_reject_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td);pkg=base/'pkg';pkg.mkdir();(pkg/'FILES.sha256').write_text('fixture');write(pkg/'PHYSICAL_POOL_50.json',{});write(pkg/'PRIOR_INPUT_LOCK.json',{})
            prior=base/'prior';prior.mkdir();out=base/'out';calls=[];fail=True
            identity=dict(client='v',server='v',map_sha256=hashlib.sha256(b'map').hexdigest())
            world=SimpleNamespace(get_actors=lambda:[],get_map=lambda:SimpleNamespace(to_opendrive=lambda:'map'))
            client=SimpleNamespace(set_timeout=lambda t:None,get_world=lambda:world,get_client_version=lambda:'v',get_server_version=lambda:'v')
            def imported(prior,out,jobs):
                d=out/'prior_input';d.mkdir();write(d/'carla_identity.json',identity)
                for cid,c in jobs:
                    q=d/(cid+'_'+c);q.mkdir();(q/('B_PHY_'+c+'_scene.jsonl')).write_text('')
                return evidence(d)
            def child(command,**kw):
                folder=Path(command[command.index('--out')+1]);c=command[command.index('--condition')+1];folder.mkdir();calls.append(c)
                if fail and c=='C1':return SimpleNamespace(returncode=2)
                reference=dict(status='CONTACT_WITH_DECLARED_REFERENCE',first_reference_action=None)
                write(folder/'smoke_summary.json',dict(status='INFORMATION_REFERENCE_COMPLETE',results=[dict(outcome='COLLISION',information_reference=reference)]))
                (folder/('B_PHY_'+c+'_scene.jsonl')).write_text('');return SimpleNamespace(returncode=0)
            argv=['run_reference.py','--root',str(base),'--out',str(out),'--prior-results',str(prior),'--execute','--exclusive-world']
            with patch.object(runner,'HERE',pkg),patch.object(runner,'schedule',lambda p:[('GHO_Q02','C0'),('GHO_Q02','C1')]),patch.object(runner,'import_prior',imported),patch.object(runner,'snapshot',lambda p:{}),patch.object(runner,'check',lambda p:dict(mismatches=[])),patch('verify_package.main',lambda:None),patch.dict(sys.modules,{'carla':SimpleNamespace(Client=lambda *a:client)}),patch.object(runner.subprocess,'run',child),patch.object(sys,'argv',argv),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit):runner.main()
                self.assertEqual(calls,['C0','C1']);self.assertEqual(len(read(out/'state.json')['records']),1)
                self.assertTrue(list(base.glob('out_review_*.tar.gz')))
                fail=False;sys.argv=['run_reference.py','--root',str(base),'--out',str(out),'--execute','--exclusive-world','--resume']
                runner.main();self.assertEqual(calls,['C0','C1','C1']);self.assertEqual(len(read(out/'state.json')['records']),2)
                self.assertIsNone(read(out/'summary.json')['error'])
                # Contact is an outcome, not an infrastructure stop.
                self.assertEqual(read(out/'summary.json')['status_counts']['CONTACT_WITH_DECLARED_REFERENCE'],2)
                (out/'GHO_Q02_C0_a1/smoke_summary.json').write_text('{}')
                with self.assertRaises(ValueError):runner.main()


if __name__=='__main__':unittest.main()
