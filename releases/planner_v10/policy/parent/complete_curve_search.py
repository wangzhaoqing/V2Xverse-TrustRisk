"""Complete the smooth lateral/longitudinal family after coarse certification fails.

Producing a kinematically valid coarse curve is not proof that the family has
a safe executable member. Search the complementary smooth family only after
all original members fail the existing complete certification chain. This is
a bounded coverage improvement, not a claim of search completeness.
"""
from pathlib import Path
import shutil


CONTRACT = 'certification_driven_smooth_family_completion_v1'
JOINS_M = (2., 3., 4., 6., 9., 12., 16.)


def identity(candidate):
    return (candidate.path.points.tobytes(), candidate.waypoints.tobytes(),
            float(candidate.command_speed))


def supplement(lattice, manager, module, reference, offsets, speed_cap, original):
    from .curve_fallback import fallback
    seen = {identity(c) for _, c in original}
    for shift, candidate in fallback(lattice, manager, module, reference,
                                     tuple(offsets), speed_cap, JOINS_M):
        key = identity(candidate)
        if key in seen:
            continue
        seen.add(key)
        candidate.kinematic_proof.update(original_family_empty=False,
            search_contract=CONTRACT,
            search_reason='original_family_has_no_fully_certified_execution')
        yield shift, candidate


def stage(folder):
    package = Path(folder) / 'l2_field'
    target = package / 'risk_planner.py'
    source = target.read_text()
    start = source.index('            rows=[];ranked=[]\n')
    end_marker = '            chosen=self.select_moving(field,actor,ranked,rows,data)\n'
    end = source.index(end_marker, start) + len(end_marker)
    block = source[start:end]
    if source.count(end_marker) != 1 or source.count('            rows=[];ranked=[]\n') != 1:
        raise ValueError('Unrecognized original ranking/selection implementation')
    # Keep the original cost and complete select/certify path verbatim. A
    # successful original selection never generates or evaluates supplements.
    body = block.split('\n', 1)[1]
    body = ''.join('    ' + line if line.strip() else line
                   for line in body.splitlines(keepends=True))
    replacement = '''            from .complete_curve_search import supplement, CONTRACT as SEARCH_CONTRACT
            from . import lattice as search_lattice
            rows=[]
            original_pool=pool
            data['search_coverage']=dict(contract=SEARCH_CONTRACT,stages=[],expanded=False)
            for search_stage in (0,1):
                if search_stage:
                    pool=list(supplement(search_lattice,manager,self.module,reference,
                        data['offset_choices'],min(8.,data['speed_limit_mps']),original_pool))
                    # Preserve the same observation-based pedestrian lane restriction.
                    restriction=data.get('pedestrian_approach')
                    if restriction is not None:
                        pool=[item for item in pool if abs(item[0]-restriction['center_offset_m'])
                              <=restriction['offset_tolerance_m']+.001]
                    data['search_coverage']['expanded']=True
                ranked=[]
''' + body + '''                data['search_coverage']['stages'].append(dict(stage=search_stage,
                    generated=len(pool),selection=dict(data['control_preview_selection'])))
                if chosen is not None:
                    break
'''
    source = source[:start] + replacement + source[end:]
    compile(source, str(target), 'exec')
    target.write_text(source)
    shutil.copyfile(str(Path(__file__)), str(package/'complete_curve_search.py'))
