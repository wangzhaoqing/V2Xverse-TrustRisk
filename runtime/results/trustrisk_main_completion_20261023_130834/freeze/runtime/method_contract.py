import re
METHODS={'M0':('0','perception'),'M1':('1','perception'),'B_PHY':('1','perception'),'M2':('1','perception'),'O_CV':('1','oracle')}
JOBS=[(method,condition,delay) for method in ['M0','M1','M2','O_CV'] for condition,delay in [('C0','0'),('C1','0.4')]]

def audit_mode(text,method):
    enabled,mode=METHODS[method]
    markers=re.findall(r'\[TrustRisk FrozenBridge\] enabled=(True|False), mode=(\w+)',text)
    expected=('True' if enabled=='1' else 'False',mode)
    matched=bool(markers) and all(tuple(m)==expected for m in markers)
    june=re.findall(r'\[JuneBridge\] enabled=(True|False)',text)
    if method=='M1': matched=matched and '[M1] shared_input_fixed_ttc_brake development_config' in text
    if method=='B_PHY': matched=matched and '[B_PHY] adapter=keep_cruise_only safety_evaluated=False' in text
    return dict(expected=expected,markers=markers,mode_verified=matched and bool(june) and all(v=='False' for v in june),
                source_semantics='CoDriving with shared NAV_PP_V1 steering; TrustRisk disabled; not untouched native or B_PHY' if method=='M0' else 'GT current state + CV with REC_CAND_V5 and shared NAV_PP_V1; no future truth' if method=='O_CV' else ('full physical keep/cruise without risk arbitration' if method=='B_PHY' else ('shared perception and full physical geometry; M1 fixed TTC brake' if method=='M1' else 'fused detected boxes + tracker with REC_CAND_V5 and shared NAV_PP_V1')),
                scope='startup identity audit, not complete GT-isolation proof')
