"""Supplemental paired analysis, clustered by frozen physical instance."""
import random
FAMILIES=['GHO','ULT','IVI','CUT','RTV']
def quantile(v,p):
    v=sorted(v);x=(len(v)-1)*p;i=int(x);u=x-i;return v[i]*(1-u)+v[min(i+1,len(v)-1)]*u
def analyse(records,replicates=2000,seed=20261020):
    main={(r['job']['candidate_id'],r['method'],r['job']['condition']):r for r in records if r['cohort']=='MAIN'}
    rec={(r['job']['candidate_id'],'NO_REC',r['job']['condition']):r for r in records if r['cohort']=='REC_ABLATION'}
    by=dict(main);by.update(rec);groups={f:sorted({r['job']['candidate_id'] for r in records if r['cohort']=='MAIN' and r['job']['family']==f}) for f in FAMILIES}
    rng=random.Random(seed);draws=[[rng.choice(groups[f]) for f in FAMILIES for _ in groups[f]] for _ in range(replicates)];ids=[cid for f in FAMILIES for cid in groups[f]];out=[]
    for comparator in ['M0','M1','NO_REC']:
        for condition in ['ALL','C0','C1']:
            conditions=['C0','C1'] if condition=='ALL' else [condition]
            for metric in ['collision','native_infraction_screened_completed']:
                values={};missing=0
                for cid in ids:
                    lo=hi=0.
                    for c in conditions:
                        a=by.get((cid,'M2',c));b=by.get((cid,comparator,c))
                        def value(v):return None if v is None else int(v['endpoint']['collision'] if metric=='collision' else v[metric])
                        av=value(a);bv=value(b);missing+=(av is None)+(bv is None)
                        al,ah=(0.,1.) if av is None else (av,av);bl,bh=(0.,1.) if bv is None else (bv,bv)
                        lo+=al-bh;hi+=ah-bl
                    values[cid]=(lo/len(conditions),hi/len(conditions))
                # All five frozen families have10 instances: equal-family macro equals this mean.
                bounds=[sum(values[cid][k] for cid in ids)/len(ids) for k in [0,1]]
                boots=[[sum(values[cid][k] for cid in draw)/len(draw) for k in [0,1]] for draw in draws]
                out.append(dict(comparison='M2_MINUS_'+comparator,condition=condition,metric=metric,physical_instances=len(ids),difference_bounds=bounds,
                    paired_cluster_sensitivity_envelope95=[quantile([b[0] for b in boots],.025),quantile([b[1] for b in boots],.975)],missing_values=missing,replicates=replicates,seed=seed,
                    scope='Post-outcome supplemental native-infraction screen. Bounded missing binary values remain unknown; fixed-layout clustering, reused earlier full-M2 batch for ablation. Zero observed difference is not equivalence or population-zero-risk proof.'))
    return out
