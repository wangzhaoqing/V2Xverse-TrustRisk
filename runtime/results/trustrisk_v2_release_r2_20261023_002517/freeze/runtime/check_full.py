"""Read-only source identity check. No install, CARLA, freeze or score changes."""
import hashlib
import json
import sys
from pathlib import Path

EXPECTED = {
    'simulation/leaderboard/team_code/trustrisk/multilevel_decision.py': 'd3c4e777a20a897cd6031db34cb331784267a506bb4f726a70d145708603f2ac',
    'simulation/leaderboard/team_code/pnp_infer_action_e2e.py': 'de1b2c313aceed81d4f2c0c1fd3994cbbba00539077776395191bfeb83878af8',
    'simulation/leaderboard/team_code/trustrisk/oracle.py': 'be2c48ba7dbcef9294167fd2f135c073b6e7d6843457173c930f8c256f0857d9',
    'simulation/leaderboard/team_code/trustrisk/physical_geometry.py': '28de181aa36f50fcb1ebbcaa731409b4a56a71fd1a0e988be222ef8ab5832ec5',
    'simulation/leaderboard/team_code/trustrisk/road_policy.py': '7ed6e5c78457a4260964f389922abd8edf469bca0f22e1636a9249a36a82fedb',
    'simulation/leaderboard/team_code/trustrisk/route_resync.py': '60ae3369e58e2a2eb5a38c216f71facc9597a5a8f38680a086e071964d247e5d',
    'simulation/leaderboard/team_code/trustrisk/tracker.py': '25d23db3af69c6fc7d24ddebc1053956915e70fda25301d4e37173efabf27fdd',
    'simulation/leaderboard/team_code/v2x_controller.py': 'eb31e8204623941d358ed7362acc71c66ee2eeb3785c240d4e54a3b0bd60bf42',
    'opencood/utils/common_utils.py': '334d9a7e1727efdb7d6e6695f03371cf226ecc93c0bea83682640ab9b97bb4d3',
    'simulation/leaderboard/team_code/pnp_agent_e2e.py': '8200cf305febcad70d94cc492b8b6c43e370bbb2a50663baae7dcf226873152c',
    'simulation/leaderboard/team_code/trustrisk/runtime.py': '9e9c7e070ace85144ed780dbe8d483a0d6bf15452c73e36cd841f1f4ad6fceab',
    'simulation/leaderboard/team_code/trustrisk/types.py': '64f987e4c7626d92f49ef126654f963acfd063a443824d782e295fe670b77978',
    'simulation/leaderboard/team_code/trustrisk/geometry.py': '302ad6ac166a3af1909efe988be8d58e241d6ad73ed84bbca883836c7ea6319c',
}
ABSENT = ('vru_recovery_guard.py', 'perception_geometry.py')


def check(root):
    mismatches = []
    for rel, expected in EXPECTED.items():
        path = root / rel
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else 'MISSING'
        if actual != expected:
            mismatches.append(dict(path=rel, expected=expected, actual=actual))
    for name in ABSENT:
        rel = 'simulation/leaderboard/team_code/trustrisk/' + name
        if (root / rel).exists():
            mismatches.append(dict(path=rel, expected='ABSENT', actual='EXISTS'))
    return dict(status='KNOWN_FULL_SOURCE_MATCH' if not mismatches else 'MISMATCH',
                checked_source_files=len(EXPECTED), mismatches=mismatches,
                runtime_modified=False, carla_started=False, automatic_freeze=False,
                note='Known source identity only; not a complete environment/model/scenario inventory or safety approval.')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python check_research_full_20260930.py PROJECT_ROOT')
    result = check(Path(sys.argv[1]).resolve())
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if not result['mismatches'] else 1)
