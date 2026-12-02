import json,hashlib

def merge(prior,new):
 rows=[dict(c,evidence_origin='PRIOR_BATCH') for c in prior]+[dict(c,evidence_origin='NEW_BATCH') for c in new]
 keys=[(r['candidate_id'],r['method'],r['condition']) for r in rows]
 if len(keys)!=len(set(keys)):raise ValueError('Duplicate cell; no silent replacement')
 expected={('ULT_B',m,c) for m in ['M0','M1','M2','O_CV'] for c in ['C0','C1']}
 if any(k not in expected for k in keys):raise ValueError('Unexpected cell')
 complete=len(rows)==8 and set(keys)==expected and all(r['status']=='METHOD_EVIDENCE_COMPLETE' for r in rows)
 return dict(cells=rows,collected=len(rows),planned=8,development_evidence_complete=complete,formal_runs=0,automatic_safety_pass=False,G0_G1='NOT_APPROVED',scope='Cross-batch developmental comparison on same candidate. Completion includes collision outcomes; not formal statistics or proof of module benefit. Oracle is privileged reference.')

def combine(here,cells):
 prior=json.loads((here/'PRIOR_ULT.json').read_text())
 if hashlib.sha256((here/'cases/ULT_B.json').read_bytes()).hexdigest()!=prior['case_sha256']:raise ValueError('Prior case identity mismatch')
 for n,h in prior['common_runtime'].items():
  if hashlib.sha256((here/n).read_bytes()).hexdigest()!=h:raise ValueError('Prior common runtime mismatch: '+n)
 d=merge(prior['cells'],cells);d['prior_archive_sha256']=prior['archive_sha256'];return d
