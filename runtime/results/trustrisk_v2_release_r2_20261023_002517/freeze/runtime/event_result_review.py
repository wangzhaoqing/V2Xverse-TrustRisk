"""Keep official and diagnostic event evidence distinct; no official zero imputation."""
COLLISION_KEYS=['collisions_pedestrian','collisions_vehicle','collisions_layout']

def reconcile(official,scene_end,outcome,controlled):
 callbacks=scene_end.get('collision_events',[]);counts={};missing=[]
 for key in COLLISION_KEYS:
  values=[]
  for r in official:
   v=(r.get('infractions') or {}).get(key)
   if isinstance(v,list):values.append(len(v))
   else:missing.append(key)
  counts[key]=sum(values) if official and len(values)==len(official) else None
 statuses=[str(r.get('status','')) for r in official]
 has_crash=any('crash' in s.lower() or 'error' in s.lower() or 'couldn' in s.lower() for s in statuses)
 structurally_complete=bool(official) and not missing and all(isinstance(r.get('scores'),dict) and r['scores'] for r in official)
 usable=structurally_complete and not controlled and not has_crash
 positive=any(v is not None and v>0 for v in counts.values())
 official_contact=True if positive else (False if usable else None)
 return dict(outcome=outcome,diagnostic_callback_contact=bool(callbacks),diagnostic_callback_events=len(callbacks),
  official_records=len(official),official_statuses=statuses,raw_official_collision_counts=counts,
  official_collision_confirmed=official_contact,official_scores_usable=usable,
  status='NATIVE_OFFICIAL_RECORD_AVAILABLE' if usable else ('CONTROLLED_TERMINAL_PARTIAL_OFFICIAL_RECORD' if controlled else 'OFFICIAL_RECORD_INCOMPLETE'),
  contact_source_disagreement=bool(usable and bool(callbacks)!=official_contact),
  formal_primary_endpoint_qualified=False,
  limitation='Positive raw official events are retained. Missing/partial official records do not imply zero official collision. Controlled pilot terminal is not a valid leaderboard score by itself.')
