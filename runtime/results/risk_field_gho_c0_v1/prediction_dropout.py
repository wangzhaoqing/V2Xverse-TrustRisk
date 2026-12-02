"""Scheduled all-pedestrian prediction-message suppression, not actor removal."""
import json,os
from pathlib import Path
from development_events import dropout_active
def install(agent):
    if getattr(agent,'_prediction_dropout_installed',False):return
    for runtime in agent.infer.trust_risk_runtime:
        original=runtime.get_predictions
        def wrap(original):
            def observed(*args,**kwargs):
                raw=original(*args,**kwargs)
                scene=agent._gho_scene;now=scene.world.get_snapshot().timestamp.elapsed_seconds
                elapsed=None if scene.trigger.time is None else now-scene.trigger.time
                active=dropout_active(scene.case.get('development_event',{}),elapsed)
                delivered=[p for p in raw if p.label!=1] if active else raw
                path=Path(os.environ['TRUSTRISK_RSU_TRACE']);path=path.with_name(path.stem.replace('_timing','')+'_dropout.jsonl')
                with path.open('a',encoding='utf8') as f:f.write(json.dumps(dict(step=agent.step,elapsed=elapsed,active=active,
                    input_count=len(raw),output_count=len(delivered),suppressed_ids=[p.track_id for p in raw if active and p.label==1],
                    layer='fused pedestrian CV prediction messages before decision',target_actor_removed=False))+'\n')
                return delivered
            return observed
        runtime.get_predictions=wrap(original)
    agent._prediction_dropout_installed=True
