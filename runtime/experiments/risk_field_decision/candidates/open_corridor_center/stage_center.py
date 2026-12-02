"""Apply public-route centering to free, nonterminal nominal recovery."""
from pathlib import Path


def stage(folder):
    root = Path(folder)/'l2_field'
    center = root/'terminal_centering.py'
    planner = root/'risk_planner.py'
    center_text = center.read_text()
    planner_text = planner.read_text()
    def swap(text,old,new):
        if text.count(old)!=1:
            raise ValueError('Unrecognized centering adapter anchor '+old)
        return text.replace(old,new)
    center_text=swap(center_text,'def recovery_reference(frame):',
                     'def recovery_reference(frame, include_open_approach=False):')
    center_text=swap(center_text,'or remaining > 18.:','or (remaining > 18. and not include_open_approach):')
    planner_text=swap(planner_text,'            centering_reference = recovery_reference(data)',
        '''            centering_reference = recovery_reference(data)
            open_reference = None
            if centering_reference is None and data['original_level'] <= 1:
                open_reference = recovery_reference(data, include_open_approach=True)''')
    # Use the signed full-pool distance from the complete spatial sweep;
    # leave crossing/blocking corridors to the original ranking.
    planner_text=swap(planner_text,'                centering = centering_cost(centering_reference, xy)',
        '''                centering = centering_cost(centering_reference, xy)
                if (open_reference is not None and continuation.get('load') == 0.
                        and continuation.get('min_enclosing_sat_gap_m') is not None
                        and continuation['min_enclosing_sat_gap_m'] > 0.):
                    centering = centering_cost(open_reference, xy)
                    continuation = dict(continuation, open_approach_centering_cost=centering)''')
    compile(center_text,str(center),'exec')
    compile(planner_text,str(planner),'exec')
    center.write_text(center_text)
    planner.write_text(planner_text)
