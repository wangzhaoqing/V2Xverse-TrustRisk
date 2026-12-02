import copy,json,math,sys,tempfile,unittest
from pathlib import Path
from calibration_rules import aligned_case,timing_variant,reference_action,visibility,pair_label,read,write,review,MAP_SHA
from motion import Follower,lengths,sample

HERE=Path(__file__).resolve().parent

class Tests(unittest.TestCase):
 def test_alignment_measured_once(self):
  c=read(HERE/'cases/IVI_LAYOUT_01.json');e=dict(solo_path_screen=True,ego_crossing_elapsed_s=8.3);t=dict(solo_path_screen=True,target_crossing_elapsed_s=11.7)
  x=aligned_case(c,e,t)
  self.assertAlmostEqual(x['ego_start_delay_s'],3.4);self.assertEqual(x['target_start_delay_s'],0)
  self.assertEqual(c['ego_start_delay_s'],0)
  e['solo_path_screen']=False
  with self.assertRaises(ValueError):aligned_case(c,e,t)

 def test_walker_delay_reaches_actual_trigger(self):
  c=read(HERE/'cases/GHO_LAYOUT_01.json')
  x=aligned_case(c,dict(solo_path_screen=True,ego_crossing_elapsed_s=8.),dict(solo_path_screen=True,target_crossing_elapsed_s=3.))
  self.assertEqual(x['start_delay_s'],5.)
  self.assertEqual(x['target_start_delay_s'],0.)
  for mode in ['ego_solo','target_solo']:
   y=timing_variant(x,mode);self.assertEqual(y['start_delay_s'],0)
  self.assertTrue(timing_variant(x,'ego_solo')['target_hold'])

 def test_delay_budget_no_unbounded_search(self):
  c=read(HERE/'cases/IVI_LAYOUT_01.json')
  with self.assertRaises(ValueError):aligned_case(c,dict(solo_path_screen=True,ego_crossing_elapsed_s=1.),dict(solo_path_screen=True,target_crossing_elapsed_s=50.))

 def test_reference_yields_then_releases(self):
  for family in ['ULT','RTV']:
   c=read(HERE/'cases'/(family+'_LAYOUT_01.json'))
   self.assertGreaterEqual(c['reference_hold_ego_s'],c['turn_range_s'][0])
   r=dict(ego_s=c['reference_hold_ego_s'],target_s=0,ego={},target={})
   self.assertTrue(reference_action(c,r)[1]);r['target_s']=c['target_exit_s']+.1
   self.assertFalse(reference_action(c,r)[1])

 def test_occlusion_is_between_observer_and_target(self):
  e=dict(transform=dict(x=0.,y=0.,z=0.));t=dict(x=10.,y=0.,z=1.5)
  o=dict(x=5.,y=0.,z=1.5,yaw=0.,ex=1.,ey=1.,ez=1.)
  self.assertTrue(visibility(e,t,o));o['x']=15.;self.assertFalse(visibility(e,t,o));o['x']=5.;o['y']=3.;self.assertFalse(visibility(e,t,o))

 def test_no_repeat_without_contact_and_clean_reference(self):
  base=dict(family='GHO',invalid_execution=False,target_motion_observed=True,target_driving_surface_screen=True,
   body_surface_before_pair_contact={'ego':dict(frames=10,outside_driving=[])},collision_callbacks=[],pair_collision_callbacks=[],
   centre_ray_geometry=dict(samples=10,blocked=5))
  r=dict(invalid_execution=False,clean_reference=True)
  self.assertEqual(pair_label(base,r),'NO_COAST_CONTACT_OBSERVED')
  event=dict(frame=45);base['collision_callbacks']=[event];base['pair_collision_callbacks']=[event]
  self.assertEqual(pair_label(base,r),'COAST_CONTACT_AND_CLEAN_PRIVILEGED_REFERENCE')
  base['centre_ray_geometry']['blocked']=10
  self.assertEqual(pair_label(base,r),'GHO_GEOMETRIC_OCCLUSION_REVIEW')
  r['clean_reference']=False;self.assertEqual(pair_label(base,r),'REFERENCE_OR_SURFACE_REVIEW')

 def test_identity_geometry_and_fixed_budget(self):
  import hashlib
  cases=read(HERE/'CANDIDATES.json');self.assertEqual(len(cases),5)
  for q in cases:
   c=read(HERE/q['file']);self.assertEqual(hashlib.sha256((HERE/q['file']).read_bytes()).hexdigest(),q['sha256'])
   self.assertEqual(c['opendrive_sha256'],MAP_SHA)
   self.assertIsNone(c['risk_level']);self.assertFalse(c['formal_qualified'])
   self.assertGreater(lengths(c['ego_path'])[-1]-c['post_turn_gate_ego_s'],20)
  plan=read(HERE/'PLAN.json');self.assertEqual(plan['solo_probes']+plan['maximum_initial_pair_probes']+plan['maximum_selective_repeat_probes'],40)

 def test_raw_review_catches_tampered_control_and_missing_surface(self):
  # Synthetic states test review logic only; they are not CARLA physics validation.
  c=read(HERE/'cases/IVI_LAYOUT_01.json');f=Follower(c['ego_path']);projection=Follower(c['ego_path'])
  arc=lengths(c['ego_path']);tar=lengths(c['target_path']);records=[];surfaces=[];last=False
  for i in range(1,131):
   settling=i<=40;s=0. if settling else min(i-40.,arc[-1]-.8)
   ts=0. if settling else min(i-40.,tar[-1]-.8)
   def body(path,arc,s,identity):
    p=sample(path,arc,s);return dict(p,id=identity,speed=0. if settling else 8.,ex=2.4,ey=1.,ez=.8,transform=dict(p))
   e=body(c['ego_path'],arc,s,101);t=body(c['target_path'],tar,ts,102);pos,_=projection.locate(t)
   motion=not settling;sampled=i%4==0 or(motion and not last);last=motion
   command,_,_,_=f.command(e,c['ego_speed_mps'],settling)
   records.append(dict(frame=i,t=i*.05,elapsed=max(0,(i-41)*.05),staging=settling,settling=settling,
    ego=e,target=t,ego_s=s,target_s=ts,target_on_ego_s=pos,target_motion_commanded=motion,
    target_path_completed=ts>=tar[-1]-1,sampled_obb_overlap=False,sampled_surface=sampled,
    issued_control=command,speed_command=c['ego_speed_mps'],rule='NO_HAZARD_AVOIDANCE'))
   if sampled:surfaces.append(dict(frame=i,staging=settling,roles={role:dict(all_samples_driving=True) for role in ['ego','target']}))
  root=HERE.parent/'layout_physics_local_fixtures_20261020';root.mkdir(exist_ok=True)
  # Unique fixture directory is preserved; no user data is removed.
  folder=root/(__import__('uuid').uuid4().hex);folder.mkdir()
  write(folder/'PHY_scene_end.json',dict(collision_events=[]));write(folder/'startup_commit.json',dict(success=True,bootstrap_ticks=1,actor_ids=[101,102]))
  def dump():
   (folder/'diagnostics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf8')
   (folder/'PHY_reference_surface.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in surfaces),encoding='utf8')
  dump();r=review(folder,c,'coast','EXIT_AND_TAIL_COMPLETE',[],[])
  self.assertFalse(r['invalid_execution']);self.assertTrue(r['tail_complete'])
  records[-1]['issued_control']['brake']+=.2;dump();r=review(folder,c,'coast','EXIT_AND_TAIL_COMPLETE',[],[])
  self.assertTrue(r['control_replay_errors']);self.assertTrue(r['invalid_execution'])
  records[-1]['issued_control']['brake']-=.2;surfaces.pop();dump()
  r=review(folder,c,'coast','EXIT_AND_TAIL_COMPLETE',[],[]);self.assertFalse(r['surface_records_complete']);self.assertTrue(r['invalid_execution'])

if __name__=='__main__':unittest.main()
