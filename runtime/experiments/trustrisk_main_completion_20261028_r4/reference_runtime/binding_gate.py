"""Require observed separation, not merely different parameter hashes."""
import math

def review(records):
    errors=[];families={}
    for family in ['ULT','RTV']:
        selected=[r for r in records if r['case'].startswith(family+'_')]
        expected={family+'_P'+str(i) for i in range(3)}
        if len(selected)!=3 or {r['case'] for r in selected}!=expected:
            errors.append(family+': incomplete/duplicate binding cases');continue
        releases=[]
        for r in sorted(selected,key=lambda x:x['case']):
            b=r.get('binding',{});release=b.get('first_release')
            if not b.get('binding_verified') or not b.get('release_observed') or not release:
                errors.append(r['case']+': target release/binding not observed');continue
            values=[release.get('elapsed'),release.get('ego_s')]
            if any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in values):
                errors.append(r['case']+': invalid release observation');continue
            releases.append(dict(case=r['case'],elapsed=values[0],ego_s=values[1]))
        families[family]=releases
        if len(releases)==3:
            if min(abs(a['elapsed']-b['elapsed']) for i,a in enumerate(releases) for b in releases[i+1:])<.05-1e-6:
                errors.append(family+': distinct configured profiles collapse to same observed release')
    return dict(accepted_for_development=not errors,errors=errors,families=families,
        minimum_release_time_difference_s=.05,G0_G1='NOT_APPROVED',
        scope='M0 observed release separation plus per-frame contract binding; not L/B/H or safety approval. '
              'Collision remains an outcome. Missing exposure cannot establish separation.')
