"""Rank all existing coarse and smooth candidates with the same cost and gates."""
from pathlib import Path
import shutil

CONTRACT='global_existing_motion_family_cost_order_v1'


def combine(lattice,manager,module,reference,offsets,cap,original,data):
    from .complete_curve_search import supplement
    extra=list(supplement(lattice,manager,module,reference,offsets,cap,original))
    restriction=data.get('pedestrian_approach')
    if restriction is not None:
        extra=[item for item in extra if abs(item[0]-restriction['center_offset_m'])<=restriction['offset_tolerance_m']+.001]
    for _,candidate in extra:
        candidate.kinematic_proof.update(search_contract=CONTRACT,
            search_reason='rank_complete_existing_families_before_certification')
    data['joint_family_counts']=dict(original=len(original),supplemental=len(extra))
    return list(original)+extra


def stage(folder):
    package=Path(folder)/'l2_field';target=package/'risk_planner.py';source=target.read_text()
    old="            original_pool=pool\n            data['search_coverage']=dict(contract=SEARCH_CONTRACT,stages=[],expanded=False)\n            for search_stage in (0,1):"
    new="""            from .global_motion_search import combine, CONTRACT as GLOBAL_SEARCH_CONTRACT
            original_pool=pool
            pool=combine(search_lattice,manager,self.module,reference,data['offset_choices'],
                min(8.,data['speed_limit_mps']),original_pool,data)
            data['search_coverage']=dict(contract=GLOBAL_SEARCH_CONTRACT,stages=[],expanded=True)
            for search_stage in (0,):"""
    if source.count(old)!=1:raise ValueError('Expected original intent-partition stage')
    source=source.replace(old,new);compile(source,str(target),'exec');target.write_text(source)
    shutil.copyfile(str(Path(__file__)),str(package/'global_motion_search.py'))
