"""Stage a public-route centering preference for unoccupied recovery approaches."""
from pathlib import Path


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unrecognized centering adapter anchor: " + old)
    return text.replace(old, new)


def stage(folder):
    root = Path(folder) / "l2_field"
    center = root / "terminal_centering.py"
    planner = root / "risk_planner.py"
    original_center = center.read_text()
    center_text = replace_once(original_center, "def recovery_reference(frame):",
                               "def recovery_reference(frame, include_open_approach=False):")
    center_text = replace_once(center_text, "or remaining > 18.:",
                               "or (remaining > 18. and not include_open_approach):")
    center_text = replace_once(center_text, "    if alignment.get('heading_error_deg', float('inf')) > 15.:",
        """    if include_open_approach and not np.isfinite(alignment.get('heading_error_deg', float('inf'))):
        return None
    if alignment.get('heading_error_deg', float('inf')) > 15.:""")
    center_text += """

def unoccupied_center(corridors):
    \"\"\"Require positive enclosing-body separation on every unshifted geometry.\"\"\"
    observed = False
    for result in corridors:
        observed = True
        gap = result.get('min_enclosing_sat_gap_m')
        if (result.get('load') != 0. or gap is None or not np.isfinite(gap)
                or gap <= 0.):
            return False
    return observed
"""
    planner_text = planner.read_text()
    planner_text = replace_once(planner_text, "import centering_cost, recovery_reference",
                                "import centering_cost, recovery_reference, unoccupied_center")
    planner_text = replace_once(planner_text, "            centering_reference = recovery_reference(data)",
        """            centering_reference = recovery_reference(data)
            open_reference = None
            if centering_reference is None:
                approach = recovery_reference(data, include_open_approach=True)
                if approach is not None and unoccupied_center(
                        corridor.score(candidate) for shift, candidate in pool if shift == 0.):
                    open_reference = approach
            data['open_approach_centering'] = open_reference is not None""")
    planner_text = replace_once(planner_text, "                centering = centering_cost(centering_reference, xy)",
        """                centering = centering_cost(centering_reference, xy)
                if open_reference is not None:
                    centering = centering_cost(open_reference, xy)
                    continuation = dict(continuation, open_approach_centering_cost=centering)""")
    planner_text = replace_once(planner_text, "terminal_centering_cost=centering, cost=",
                                "terminal_centering_cost=centering if open_reference is None else 0., cost=")
    compile(center_text, str(center), 'exec')
    compile(planner_text, str(planner), 'exec')
    center.write_text(center_text)
    planner.write_text(planner_text)
