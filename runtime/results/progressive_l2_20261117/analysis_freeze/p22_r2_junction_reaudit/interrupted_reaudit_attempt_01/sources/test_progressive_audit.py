"""Reject self-consistent-looking but physically or operationally false evidence."""
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

import progressive_audit as audit


def corridor_xml(roads=None):
    lanes=''.join('<lane id="%s" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/>'
        '<roadMark sOffset="0" type="%s" laneChange="%s"/></lane>'%(identifier,mark,change)
        for identifier,mark,change in ((-1,'broken','both'),(-2,'broken','both'),(-3,'solid','none')))
    default='<road id="1" length="100" junction="-1"><planView><geometry s="0" x="0" y="0" hdg="0" length="100"><line/></geometry></planView>'\
        '<elevationProfile><elevation s="0" a="0" b="0" c="0" d="0"/></elevationProfile><lanes><laneOffset s="0" a="0" b="0" c="0" d="0"/>'\
        '<laneSection s="0"><right>'+lanes+'</right></laneSection></lanes></road>'
    return '<OpenDRIVE>'+(default if roads is None else roads)+'</OpenDRIVE>'


class CorridorGeometryAuditTests(unittest.TestCase):
    def test_carla_y_inversion_and_all_driving_lane_intervals(self):
        road=audit._AuditOpenDrive(corridor_xml())
        self.assertEqual([p['key'] for p in road.projections([10.,8.75])],[(1,0,-3)])
        self.assertEqual(road.projections([10.,-8.75]),[])

    def test_global_lane_offset_elevation_and_section_relative_width(self):
        xml=corridor_xml().replace('<laneOffset s="0" a="0" b="0" c="0" d="0"/>',
            '<laneOffset s="0" a="2" b=".1" c="0" d="0"/>')
        xml=xml.replace('<elevation s="0" a="0" b="0" c="0" d="0"/>',
            '<elevation s="0" a="1" b=".2" c="0" d="0"/>')
        xml=xml.replace('<laneSection s="0">','<laneSection s="5">').replace('a="3.5" b="0"','a="3.5" b=".1"')
        road=audit._AuditOpenDrive(xml);point=road.projections([10.,-1.])
        self.assertEqual([p['key'] for p in point],[(1,0,-1)])
        self.assertAlmostEqual(point[0]['z'],3.)
        self.assertEqual(point[0]['bounds'],(-1.,3.))

    def test_arc_inverse_uses_signed_curvature_and_keeps_overlap_union(self):
        for curvature in (.02,-.02):
            xml=corridor_xml().replace('<line/>','<arc curvature="%s"/>'%curvature)
            road=audit._AuditOpenDrive(xml);station=10.;lateral=-8.75;angle=curvature*station
            x=math.sin(angle)/curvature-lateral*math.sin(angle)
            y=(1.-math.cos(angle))/curvature+lateral*math.cos(angle)
            result=road.projections([x,-y])[0]
            self.assertEqual(result['key'],(1,0,-3));self.assertAlmostEqual(result['s'],station)
        one=corridor_xml()[len('<OpenDRIVE>'):-len('</OpenDRIVE>')]
        two=one.replace('id="1" length','id="2" length').replace('a="0" b="0" c="0" d="0"/></elevationProfile>',
            'a="8" b="0" c="0" d="0"/></elevationProfile>')
        self.assertEqual({p['key'][0] for p in audit._AuditOpenDrive(corridor_xml(one+two)).projections([10.,8.75])},{1,2})

    def test_corridor_cannot_walk_from_route_lane_through_two_broken_boundaries(self):
        corridor=audit._AuditRouteCorridor(dict(route=[[1.,8.75,0.],[90.,8.75,0.]]),corridor_xml())
        self.assertEqual(corridor.anchors,{(1,0,-3)})
        self.assertEqual(corridor.allowed,{(1,0,-3),(1,0,-2)})
        self.assertTrue(corridor.lookup([10.,5.25],0.))
        self.assertFalse(corridor.lookup([10.,1.75],0.))
        self.assertFalse(corridor.lookup([10.,5.25],8.))

    def test_fixed_anchor_union_preserves_junction_connections_but_excludes_other_deck(self):
        base=corridor_xml()[len('<OpenDRIVE>'):-len('</OpenDRIVE>')]
        joined=base.replace('id="1" length','id="2" length').replace('junction="-1"','junction="5"')
        upper=base.replace('id="1" length','id="3" length').replace('a="0" b="0" c="0" d="0"/></elevationProfile>',
            'a="8" b="0" c="0" d="0"/></elevationProfile>')
        corridor=audit._AuditRouteCorridor(dict(route=[[1.,8.75,0.],[90.,8.75,0.]]),corridor_xml(base+joined+upper))
        self.assertEqual(corridor.anchors,{(1,0,-3),(2,0,-3)})
        self.assertNotIn((3,0,-3),corridor.allowed)

    def test_adjacent_permission_uses_inner_lane_outer_boundary_and_lanechange_direction(self):
        route=dict(route=[[1.,8.75,0.],[90.,8.75,0.]])
        self.assertIn((1,0,-2),audit._AuditRouteCorridor(route,corridor_xml()).allowed)
        xml=corridor_xml().replace('type="broken" laneChange="both"','type="broken" laneChange="decrease"')
        self.assertNotIn((1,0,-2),audit._AuditRouteCorridor(route,xml).allowed)
        xml=corridor_xml().replace('type="broken" laneChange="both"','type="solid" laneChange="both"')
        self.assertNotIn((1,0,-2),audit._AuditRouteCorridor(route,xml).allowed)
        xml=corridor_xml().replace('type="broken" laneChange="both"','type="none" laneChange="both"')
        self.assertIn((1,0,-2),audit._AuditRouteCorridor(route,xml).allowed)

    def test_reverse_route_and_unsupported_xml_geometry_fail_closed(self):
        with self.assertRaises(ValueError):
            audit._AuditRouteCorridor(dict(route=[[90.,8.75,0.],[1.,8.75,0.]]),corridor_xml())
        with self.assertRaises(ValueError):audit._AuditOpenDrive(corridor_xml().replace('<line/>','<spiral curvStart="0" curvEnd=".1"/>'))

    def test_batched_geometry_retains_exact_boundaries_and_agrees_with_scalar(self):
        corridor=audit._AuditRouteCorridor(dict(route=[[1.,8.75,0.],[90.,8.75,0.]]),corridor_xml())
        values=np.array([[10.,y] for y in (3.49,3.5,3.51,7.,10.5,10.51)])
        self.assertEqual(corridor.covered(values,0.).tolist(),[corridor.lookup(point,0.) for point in values])
        for curvature in (.02,-.02):
            def point(station,lateral):
                angle=curvature*station
                return [math.sin(angle)/curvature-lateral*math.sin(angle),
                        -((1.-math.cos(angle))/curvature+lateral*math.cos(angle))]
            route=dict(route=[point(station,-8.75)+[0.] for station in (1.,20.)])
            curved=audit._AuditRouteCorridor(route,corridor_xml().replace('<line/>','<arc curvature="%s"/>'%curvature))
            values=np.array([point(10.,t) for t in (-10.51,-10.5,-7.,-3.5,-3.49)])
            self.assertEqual(curved.covered(values,0.).tolist(),[curved.lookup(value,0.) for value in values])

    def test_independent_corridor_counts_stop_at_first_false_query_and_body(self):
        corridor=audit._AuditRouteCorridor(dict(route=[[1.,8.75,0.],[90.,8.75,0.]]),corridor_xml())
        def bodies():
            yield np.array([[10.,8.],[10.,1.],[10.,8.]]),dict(index=0,grid_points=3,query_points=3)
            raise AssertionError('must not materialize a body after the first failure')
        rebuilt=audit._corridor_coverage(bodies(),corridor,0.)
        self.assertFalse(rebuilt['ok']);self.assertEqual(rebuilt['query_requests'],2)
        self.assertEqual(rebuilt['materialized_query_points'],3)
        self.assertEqual(rebuilt['inside_queries'],1)
        self.assertEqual(rebuilt['failure'],dict(pose_index=0,query_index=1,world_xy=[10.,1.],
            membership=dict(inside=False,world_z=0.,driving_lane_keys_on_route_roads=[[1,0,-1]])))

    def test_fixed_topology_anchor_float_and_marking_tampering_are_independently_rejected(self):
        corridor=audit._AuditRouteCorridor(dict(route=[[1.,8.75,0.],[90.,8.75,0.]]),corridor_xml())
        topology=dict(route_points=2,terminal_points=0,minimum_direction_dot=.5,maximum_height_error_m=.5,
            numeric_tolerance_m=1e-8,lateral_hops_max=1,
            anchors=[dict(route_index=index,road_id=1,section_index=0,lane_id=-3,s_m=station,t_m=-8.75,
                heading_dot=1.,z_error_m=0.,source='published_route') for index,station in enumerate((1.,90.))],
            lateral_edges=[dict(anchor_index=index,road_id=1,section_index=0,from_lane_id=-3,to_lane_id=-2,
                shared_boundary_lane_id=-2,mark_type='broken',lane_change='both',allowed=True,reason='permitted') for index in range(2)],
            allowed_intervals=[dict(road_id=1,section_index=0,lane_id=lane,s_low_m=0.,s_high_m=100.,
                minimum_lateral_hops=hops,anchor_lane_ids=[-3],source_anchor_indices=[0,1]) for lane,hops in ((-3,0),(-2,1))])
        self.assertEqual(audit._corridor_topology(topology,corridor)['allowed_lane_keys'],[[1,0,-3],[1,0,-2]])
        for kind in ('anchor','mark','interval','edge'):
            forged=copy.deepcopy(topology)
            if kind=='anchor':forged['anchors'][0]['s_m']+=.000001
            elif kind=='mark':forged['lateral_edges'][0]['mark_type']='none'
            elif kind=='interval':forged['allowed_intervals'][0]['lane_id']=-1
            else:forged['lateral_edges']=[]
            with self.subTest(kind=kind),self.assertRaises(ValueError):audit._corridor_topology(forged,corridor)

    def test_corridor_sampler_cannot_forge_full_query_counts_hash_or_cache_totals(self):
        corridor=audit._AuditRouteCorridor(dict(route=[[1.,8.75,0.],[90.,8.75,0.]]),corridor_xml())
        points=np.array([[10.,8.],[10.,7.],[10.,6.]])
        rebuilt=audit._corridor_coverage(iter([(points,dict(index=0,grid_points=3,query_points=3,
            query_points_sha256=audit._road_array_hash(points)))]),corridor,0.)
        expected=dict(kind='fixture_physical',extent=[.5,.2])
        proof=dict(ok=True,reason='all_sampled_queries_inside',poses_planned=1,poses_checked=1,query_requests=3,query_cache_hits=1,
            inside_queries=3,body_checks=[dict(index=0,source_queries_sha256=audit._road_array_hash(points),query_points=3,
                query_requests=3,query_cache_hits=1,inside_queries=3,ok=True,failure=None)],failure=None,input=expected)
        self.assertTrue(audit._rebuild_corridor_sampler(proof,rebuilt,1,expected)['ok'])
        for mutation in ('requests','inside','hash','cache_total','cache_body','extent'):
            forged=copy.deepcopy(proof)
            if mutation=='requests':forged['body_checks'][0]['query_requests']-=1
            elif mutation=='inside':forged['inside_queries']-=1
            elif mutation=='hash':forged['body_checks'][0]['source_queries_sha256']='0'*64
            elif mutation=='cache_total':forged['query_cache_hits']+=1
            elif mutation=='cache_body':forged['body_checks'][0]['query_cache_hits']=4
            else:forged['input']['extent'][0]+=.0000000001
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                audit._rebuild_corridor_sampler(forged,rebuilt,1,expected)


class PrefixModelAuditTests(unittest.TestCase):
    def model(self,domain=False,prior=.2):
        from variants.progressive_l2.l2_field.execution_prefix import generate_prefixes
        request=dict(prior_applied_throttle=prior,initial_forward_mps=1.5,initial_actor_right_mps=.4,initial_yaw_rate_rad_s=.3,
            rear_to_actor_forward_m=1.3936,rear_to_actor_right_m=-.000002,hold_s=.2,dt_s=.005,
            command=dict(steer=.15,throttle=.5,brake=0.),
            physics=dict(wheelbase_m=2.87,maximum_steer_angle_rad=1.2,
                         steering_curve_kmh=[[0.,1.],[20.,.9]]))
        if domain:request.update(command_kind='NAV_longitudinal_domain',longitudinal_profiles=[-13.,0.,8.])
        return generate_prefixes(request)

    def test_bank_is_independently_reintegrated_for_exact_and_nav_domain(self):
        for domain in (False,True):
            model=self.model(domain)
            self.assertEqual(len(audit._rebuild_prefix_model(model)['branches']),30)

    def test_propulsion_carryover_requires_ten_complete_additional_branches_only_on_reduction(self):
        for prior,domain,n in ((.75,False,40),(.5,False,30),(.2,False,30),(.75,True,30)):
            with self.subTest(prior=prior,domain=domain):
                model=self.model(domain=domain,prior=prior)
                rebuilt=audit._rebuild_prefix_model(model)
                self.assertEqual(len(rebuilt['branches']),n)
                extra=rebuilt['branches'][30:]
                self.assertTrue(all(b['profile']=='previous_throttle8_carryover_upper'
                                    and b['acceleration_mps2']==8.*prior for b in extra))
                if extra:
                    model['branches'].pop()
                    with self.assertRaises(ValueError):audit._rebuild_prefix_model(model)

    def test_legacy_bank_remains_readable_and_cannot_be_used_as_a_carryover_bank(self):
        model=self.model()
        model['contract']=audit.EXECUTION_PREFIX_MODEL_CONTRACT
        model['request'].pop('prior_applied_throttle')
        model['input_sha256']=audit._prefix_json_hash(model['request'])
        self.assertEqual(len(audit._rebuild_prefix_model(model)['branches']),30)
        with self.assertRaises(ValueError):
            audit._bind_prefix_throttle(model,{},audit.CARRYOVER_MODEL_CONTRACT,{},0)

    def test_replayed_previous_action_is_exactly_frame_minus_one(self):
        model=self.model(prior=.75)
        own=dict(prior_throttle_source=audit.PRIOR_THROTTLE_SOURCE,prior_applied_throttle=.75)
        def check(frame,prior):
            audit._bind_prefix_throttle(model,own,audit.CARRYOVER_MODEL_CONTRACT,
                dict(frame=frame,returned_controls=[dict(throttle=prior)]),108)
        check(107,.75)
        for frame,prior in ((106,.75),(108,.75),(107,0.)):
            with self.subTest(frame=frame,prior=prior),self.assertRaises(ValueError):check(frame,prior)
        model['request'].pop('prior_applied_throttle')
        with self.assertRaises(ValueError):check(107,.75)

    def test_model_bank_tamper_cannot_repair_only_request_hash(self):
        model=self.model();model['branches'][3]['local_poses'][20][0]+=.001
        with self.assertRaises(ValueError):audit._rebuild_prefix_model(model)

    def test_model_axle_transform_and_error_envelope_are_not_free_parameters(self):
        for key,value in (('initial_rear_right_residual_mps',0.),('initial_current_curvature_inv_m',0.)):
            model=self.model();model[key]=value
            with self.assertRaises(ValueError):audit._rebuild_prefix_model(model)
        model=self.model();model['residual_envelope']['maximum_offset_m']=.05
        with self.assertRaises(ValueError):audit._rebuild_prefix_model(model)

    def test_prefix_hull_contains_every_declared_physical_corner_plus_fixed_B(self):
        model=self.model();extent=[.5,.2]
        origin=audit._prefix_local_hull(model,extent,0.)
        self.assertAlmostEqual(max(abs(p[0]) for p in origin),.2)
        for instant in (.05,.1,.15,.2):
            polygon=audit._prefix_local_hull(model,extent,instant)
            for branch in model['branches']:
                point=np.asarray(branch['local_poses'][round(instant/.005)],dtype=float)
                forward=np.array([np.sin(point[2]),np.cos(point[2])]);right=np.array([np.cos(point[2]),-np.sin(point[2])])
                for a,b in ((-1,-1),(-1,1),(1,-1),(1,1)):
                    corner=point[:2]+a*extent[0]*forward+b*extent[1]*right
                    for dx,dy in ((-1,-1),(-1,1),(1,-1),(1,1)):
                        self.assertLess(audit._prefix_outside(corner+.04*instant/.2*np.array([dx,dy]),polygon),1e-10)

    def test_prior_hull_cannot_use_future_error_growth_at_origin(self):
        model=self.model();hull=audit._prefix_local_hull(model,[.5,.2],0.)
        self.assertGreater(audit._prefix_outside([.21,0.],hull),.009)


class Evidence:
    def __init__(self, folder):
        self.folder=Path(folder)
        policy=Path(__file__).resolve().parent/'variants/progressive_l2/l2_field'
        (self.folder/'l2_field').mkdir()
        for name in ('contact.py','field.py'):
            shutil.copyfile(str(policy/name),str(self.folder/'l2_field'/name))
        (self.folder/'risk_field_agent.py').write_text('# staged agent\n')
        (self.folder/'eval_research.sh').write_text('# staged launcher\n')
        self.identity=dict(contract=audit.CONTRACT,sha256={
            str(path.relative_to(self.folder)):audit._digest(path)
            for path in self.folder.rglob('*') if path.is_file()},
            native_geometry_sha256=audit._digest(audit.ROOT/'simulation/leaderboard/team_code/trustrisk/physical_geometry.py'),
            native_parent_sha256=audit._digest(audit.ROOT/'simulation/leaderboard/team_code/trustrisk/multilevel_decision.py'))
        self.result=dict(checks=dict(evaluator_exit=True),condition='C1',overlap_frames=0)
        models=[]
        for index in range(2):
            path=self.folder/('model_'+str(index)+'.bin');path.write_bytes(bytes([index]))
            models.append(dict(path=str(path),sha256=audit._digest(path),status='torch.load_returned'))
        self.result['model_hashes']=sorted(row['sha256'] for row in models)
        self.models=models
        self.loader,self.Field=audit._load_contact(self.folder,self.identity)
        xy=[[0.,.2*i] for i in range(1,11)]
        geometry=[[0.,.2*i] for i in range(1,61)]
        bounds=[[[0.,factor*i] for i in range(1,11)] for factor in (.15,.25)]
        self.tracks=[dict(source=source,id=index,label=0,xy=[[5.,3.]]*11,
                          sigma=[.5]*11,extent=[.5,.3],yaw=0.,confidence=.9,
                          predictor='perception_cv',age=0.)
                     for source,index in (('fused',1),('ego',2),('rsu',3))]
        self.chosen=dict(gate='accepted',path='field_progressive_offset_-0.45_d6.0',
                         xy=xy,geometry=geometry,execution_bounds=bounds,speed=1.,
                         native_admissible=False,native_min_clearance=.01,peak=.99,
                         road=dict(ok=True),nominal_road=dict(ok=True),
                         execution_bounds_road=[dict(ok=True),dict(ok=True)])
        self.chosen['kinematic_proof']=dict(ok=True,horizon_steps=10,horizon_s=2.,
            maximum_lateral_acceleration_mps2=0.,lateral_limit_mps2=2.,
            steering_physics_available=True,maximum_steering_ratio=0.,geometry_support_m=12.,
            endpoint_overrun=False,stop_complete_within_horizon=False,maximum_stop_time_s=None)
        brake=copy.deepcopy(self.chosen)
        brake['xy']=[[0.,.1]]*10
        brake['execution_bounds']=[[[0.,.1]]*10,[[0.,.15]]*10]
        brake['kinematic_proof'].update(stop_complete_within_horizon=True,maximum_stop_time_s=.3)
        self.chosen['brake']=brake
        self.recertify()
        self.frames=[dict(step=8,now=1.,level=2,trigger_level=2,original_level=2,active_owned=False,
                          field_built=True,gate='selected',origin='progressive_joint',contract=audit.CONTRACT,
                          ego_extent=[.5,.2],xy=copy.deepcopy(xy),speed=1.,
                          final=self.chosen['path'],tracks=self.tracks,dt=.2,contributors=2,
                          stamps=dict(ego=1.,rsu=.6),candidates=[self.chosen],shift=-.45,
                          plan_ms=1.,sensor_ms=2.,sensor_to_control_ms=3.)]
        self.done=[dict(state='INFERENCE_COMPLETED',step=8)]
        self.timing=[dict(state='DELIVERED',step=8,consume_time=1.,configured_delay=.4,
                          scheduled_release_time=1.,sensors=[dict(source_time=.6,aoi_s=.4)])]
        self.controls=[dict(step=8,frame=108,provider='METHOD',computed_provider='METHOD',
                            returned_controls=[dict(steer=.1,throttle=.2,brake=0.,reverse=False)])]
        self.speed=[dict(step=8,decision=dict(level=2,planner_dt=.2),ego_speed=1.,command_speed_mps=1.,
                         input_waypoints=[[x,-y] for x,y in xy])]
        self.navigation=[dict(step=8,authority='SELECTED_LATERAL',applied_steer=.1,
                              nominal_steer=.05,throttle=.2,brake=0.,longitudinal_unchanged=True)]
        self.predictions=[dict(context=dict(step=8,frame=108,ego_pose=dict(x=0.,y=0.,yaw=0.),
                                           future_dt=.2,horizon_steps=10),predictions=[dict(track_id=1,label=0,
            positions=[[5.,3.]]*10,sigma=[.5]*10,confidence=.9,source='perception_cv',metadata=dict(speed=0.))])]
        self.scene=[dict(frame=108,t=1.,ego=dict(x=0.,y=0.,yaw=0.,ex=.5,ey=.2,
            speed=1.,transform=dict(x=0.,y=0.,yaw=0.)))]
        self.process=dict(status='EXITED',returncode=0,command=['bash',str(self.folder/'eval_research.sh')])

    def recertify(self,extent=None):
        field=self.Field(self.tracks,.2)
        if extent is None:extent=self.frames[0]['ego_extent'] if hasattr(self,'frames') else [.5,.2]
        for item in (self.chosen,self.chosen['brake']):
            item['contact']=self.loader(field,audit._candidate(item),.2,extent)
            assert item['contact']['ok'],item['contact']

    def archived_without_corridor(self):
        # These fixtures deliberately retain archived P17/P18/P20 contracts.
        # P21 fixtures opt in with a real pinned route and XML below.
        risk=self.folder/'l2_field/risk_planner.py'
        if risk.exists():
            risk.write_text(risk.read_text().replace('ROUTE_CORRIDOR_REQUIRED = True',
                                                    'ROUTE_CORRIDOR_REQUIRED = False'))
            self.identity['sha256']['l2_field/risk_planner.py']=audit._digest(risk)
        manifest=self.folder/'policy_manifest.json'
        if manifest.exists():
            value=json.loads(manifest.read_text());value.pop('route_corridor_contract',None)
            if 'l2_field/execution_prefix.py' not in self.identity['sha256']:
                value.pop('longitudinal_response_contract',None)
            if 'extra_modules' in value:
                value['extra_modules']=[name for name in value['extra_modules'] if name!='route_corridor.py']
            manifest.write_text(json.dumps(value));self.identity['sha256'][manifest.name]=audit._digest(manifest)

    def run(self):
        def write(name,rows):
            (self.folder/name).write_text(''.join(json.dumps(row)+'\n' for row in rows))
        for name,rows in (('field_frames.jsonl',self.frames),('M2_C1_navigation_control.jsonl',self.navigation),
                          ('M2_C1_perception.jsonl',self.predictions),('M2_C1_model_loads.jsonl',self.models),
                          ('M2_C1_scene.jsonl',self.scene)):
            write(name,rows)
        (self.folder/'evaluator_process.json').write_text(json.dumps(self.process))
        return audit.verify(copy.deepcopy(self.result),self.folder,self.identity,self.done,
                            self.timing,self.controls,self.speed)

    def append(self, gate='selected', original=3):
        row=copy.deepcopy(self.frames[-1])
        row.update(step=12,now=1.2,original_level=original,active_owned=True,gate=gate,
                   stamps=dict(ego=1.2,rsu=.8))
        self.frames.append(row)
        self.done.append(dict(state='INFERENCE_COMPLETED',step=12))
        packet=copy.deepcopy(self.timing[-1]);packet.update(step=12,consume_time=1.2,scheduled_release_time=1.2)
        packet['sensors']=[dict(source_time=.8,aoi_s=.4)];self.timing.append(packet)
        control=copy.deepcopy(self.controls[-1]);control.update(step=12,frame=112);self.controls.append(control)
        speed=copy.deepcopy(self.speed[-1]);speed['step']=12;self.speed.append(speed)
        if 'step' in speed['decision']:speed['decision']['step']=12
        nav=copy.deepcopy(self.navigation[-1]);nav['step']=12;self.navigation.append(nav)
        pred=copy.deepcopy(self.predictions[-1]);pred['context'].update(step=12,frame=112,ego_pose=dict(x=0.,y=.2,yaw=0.));self.predictions.append(pred)
        observed=copy.deepcopy(self.scene[-1]);observed.update(frame=112,t=1.2)
        observed['ego'].update(x=0.,y=.2,yaw=0.)
        observed['ego']['transform']=dict(x=0.,y=.2,yaw=0.);self.scene.append(observed)
        return row,control,speed,nav

    def executed(self):
        self.identity['braking_source']='executed_steer_hold_v1'
        source=Path(__file__).resolve().parent/'variants/progressive_l2/l2_field/tracking.py'
        shutil.copyfile(str(source),str(self.folder/'l2_field/tracking.py'))
        self.identity['sha256']['l2_field/tracking.py']=audit._digest(self.folder/'l2_field/tracking.py')
        self.chosen['backup_advisory']=True
        row=self.frames[0]
        row.update(physical_ego_extent=[.5,.2],ego_extent=[.55,.25],tracking=dict(bound_m=.05))
        prior=copy.deepcopy(self.controls[0]);prior.update(step=7,frame=107,provider='HELD_PREVIOUS',computed_provider='HELD_PREVIOUS')
        prior['returned_controls'][0]['steer']=-.02
        self.controls.insert(0,prior)
        brake=self.chosen['brake'];brake.update(path='keep+emergency_stop',speed=0.)
        brake['backup_control']=dict(steer=-.02,brake=1.,throttle=0.)
        scale=.982
        curvature=__import__('math').tan(-.02*.65*scale)/2.7
        brake['kinematic_proof'].update(contract='native_braking_rollout_v1',diagnostic_only=True,
            source='executed_steer_hold_v1',native_method='manager._emergency_stop_candidate',
            steering_source='actor.get_control().steer',steer_source='actor.get_control().steer',
            prior_applied_steer=-.02,curvature=curvature,
            mapping_source='NAV_PP_V1/v2x_controller.preview_nominal',
            steering_mapping=dict(source='NAV_PP_V1/v2x_controller.preview_nominal',
                wheelbase_m=2.7,maximum_steer_angle_rad=.65,steering_curve_kmh=[[0.,1.],[100.,.5]],
                ego_speed_mps=1.,curve_query_kmh=3.6,steering_scale=scale,
                normalized_steer=-.02,curvature_inv_m=curvature))
        self.refresh_tracking()
        return brake

    def refresh_tracking(self):
        module=audit._verified_module(self.folder/'l2_field/tracking.py',
            self.identity['sha256']['l2_field/tracking.py'],'test_tracking_fixture')
        envelope=module.TrackingEnvelope([.5,.2]);previous=None
        contexts={r['context']['step']:r['context'] for r in self.predictions}
        controls={r['step']:r for r in self.controls}
        for row in self.frames:
            pose=contexts[row['step']]['ego_pose']
            envelope.observe(previous,pose,row['now']);previous=None
            certificate=envelope.certificate(row['now'])
            row.update(physical_ego_extent=[.5,.2],ego_extent=certificate['effective_extent'],tracking=certificate)
            record=None
            if row['gate']=='selected':
                record=next(c for c in row['candidates'] if c.get('gate')=='accepted')
                for candidate in (record,record['brake']):
                    candidate['contact']=self.loader(self.Field(row['tracks'],.2),audit._candidate(candidate),.2,row['ego_extent'])
            elif row['gate']=='field_emergency':record=row.get('emergency_candidate')
            elif row['gate']=='handoff' and row['handoff'].get('execution_source')==audit.NOMINAL_EXECUTION_SOURCE:
                record=row['handoff']['candidate']
                for candidate in (record,record['brake']):
                    candidate['contact']=self.loader(self.Field(row['tracks'],.2),audit._candidate(candidate),.2,row['ego_extent'])
            if record is not None:
                previous=dict(now=row['now'],pose=pose,xy=record['xy'],
                    execution_bounds=record['execution_bounds'],geometry=record['geometry'],
                    physical_extent=[.5,.2],dt=.2,step=row['step'],frame=controls[row['step']]['frame'],
                    source='executed_progressive_'+row['gate'],contract=audit.CONTRACT)

    def geometric(self):
        """Truthful new controller evidence with separate physics provenance."""
        brake=self.executed()
        self.frames[0]['emergency_candidate']=copy.deepcopy(brake)
        source=Path(__file__).resolve().parent/'variants/progressive_l2/l2_field/execution_control.py'
        shutil.copyfile(str(source),str(self.folder/'l2_field/execution_control.py'))
        (self.folder/'navigation_control.py').write_text('# staged shared navigation controller\n')
        for name in ('l2_field/execution_control.py','navigation_control.py'):
            self.identity['sha256'][name]=audit._digest(self.folder/name)
        self.identity['execution_controller']=audit.EXECUTION_CONTROLLER
        self.execution=audit._verified_module(self.folder/'l2_field/execution_control.py',
            self.identity['sha256']['l2_field/execution_control.py'],'test_execution_fixture')
        physics=dict(wheelbase_m=2.7,maximum_steer_angle_rad=.65,
                     steering_curve_kmh=[[0.,1.],[100.,.5]])
        self.navigation_identity=dict(version='NAV_PP_V1',
            physics=[physics['wheelbase_m'],physics['maximum_steer_angle_rad'],physics['steering_curve_kmh']])
        (self.folder/'M2_C1_navigation_control.identity.json').write_text(json.dumps(self.navigation_identity))
        nav=self.navigation[0]
        nav.update(execution_controller=audit.EXECUTION_CONTROLLER,longitudinal_unchanged=False,
                   own_physics=copy.deepcopy(physics),ego_speed=self.speed[0]['ego_speed'],
                   progressive_control=dict(request=dict(version=audit.EXECUTION_CONTROLLER,
                       step=8,selected_step=8,geometry=copy.deepcopy(self.chosen['geometry']),
                       ego_speed_mps=self.speed[0]['ego_speed'],target_speed_mps=self.chosen['speed'],
                       hold_s=.2,lookahead_seconds=.6,physics=copy.deepcopy(physics),
                       limits=copy.deepcopy(self.execution.DEFAULT_LIMITS))))
        self.recompute_geometric()
        self.stage_native_postprocess()
        return nav['progressive_control']['request']

    def stage_native_postprocess(self):
        metadata=dict(audit.NATIVE_COMMAND_POSTPROCESS)
        source=audit.ROOT/metadata['source_relative_path'];target=self.folder/'actual_command_postprocess_source.py'
        shutil.copyfile(str(source),str(target))
        self.identity['sha256'][target.name]=audit._digest(target)
        self.identity['native_command_postprocess']=dict(metadata,staged_source=target.name)
        manifest=self.folder/'policy_manifest.json'
        data=json.loads(manifest.read_text()) if manifest.is_file() else {}
        data.update(native_command_postprocess=metadata,execution_controller=self.execution.VERSION)
        manifest.write_text(json.dumps(data));self.identity['sha256'][manifest.name]=audit._digest(manifest)
        agent=self.folder/'risk_field_agent.py'
        agent.write_text('from team_code.pnp_infer_action_e2e import PnP_infer\n')
        self.identity['sha256'][agent.name]=audit._digest(agent)
        observer=self.folder/'speed_probe.py'
        observer.write_text("""def observed_decision(result):
    return dict(control_mode=str(result.control_mode),physical_execution=bool(getattr(result,'physical_execution',False)))
def observed_route(route_info):
    return dict(trust_risk_enabled=bool(route_info.get('trust_risk_enabled',False)),
                trust_risk_control_mode=str(route_info.get('trust_risk_control_mode','off')))
""")
        self.identity['sha256'][observer.name]=audit._digest(observer)
        self.speed[0]['decision'].update(step=8,control_mode='recommended_trajectory',physical_execution=True)
        self.speed[0].update(trust_risk_enabled=True,trust_risk_control_mode='recommended_trajectory',physical_execution=True)
        self.navigation[0].update(original_steer=.05,original_throttle=.2,original_brake=0.)

    def recompute_geometric(self):
        """Make forged requests self-consistent to test independent joins."""
        nav=self.navigation[0]
        computed=self.execution.compute_control(nav['progressive_control']['request'])
        nav['progressive_control']['result']=computed
        if 'postprocess' in computed['proof']:nav['native_command_postprocess']=copy.deepcopy(computed['proof']['postprocess'])
        nav.update(applied_steer=computed['steer'],throttle=computed['throttle'],brake=computed['brake'])
        values={name:computed[name] for name in ('steer','throttle','brake')}
        self.controls[-1]['returned_controls'][0].update(values)
        self.speed[0]['returned_control']=values.copy()

    def small_brake(self):
        self.geometric();raw_brake=.011907624036163883
        target=1.-raw_brake*8.*.2
        self.chosen['speed']=target;self.frames[0]['speed']=target;self.speed[0]['command_speed_mps']=target
        self.navigation[0]['progressive_control']['request']['target_speed_mps']=target
        self.recompute_geometric()
        return self.navigation[0]['native_command_postprocess']

    def legacy_unbound_small_brake(self):
        """Reproduce V1 raw command semantics without retroactive normalization."""
        self.small_brake();path=self.folder/'l2_field/execution_control.py';source=path.read_text()
        source=source.replace("VERSION = 'L2_GEOMETRIC_ACCEL_V2'","VERSION = 'L2_GEOMETRIC_ACCEL_V1'")
        begin=source.index('    normalized=normalize_control(');end=source.index('    geometry_hash =',begin)
        source=source[:begin]+source[end:]
        source=source.replace("        postprocess=normalized['proof'],\n",'')
        path.write_text(source);self.identity['sha256']['l2_field/execution_control.py']=audit._digest(path)
        self.execution=audit._verified_module(path,self.identity['sha256']['l2_field/execution_control.py'],'legacy_v1_raw_command_fixture')
        self.identity['execution_controller']=audit.EXECUTION_CONTROLLER_V1
        nav=self.navigation[0];nav['execution_controller']=audit.EXECUTION_CONTROLLER_V1
        nav['progressive_control']['request']['version']=audit.EXECUTION_CONTROLLER_V1
        nav.pop('native_command_postprocess');self.recompute_geometric()
        self.identity.pop('native_command_postprocess')
        self.identity['sha256'].pop('actual_command_postprocess_source.py')
        document=json.loads((self.folder/'policy_manifest.json').read_text());document.pop('native_command_postprocess')
        document['execution_controller']=audit.EXECUTION_CONTROLLER_V1
        (self.folder/'policy_manifest.json').write_text(json.dumps(document))
        self.identity['sha256']['policy_manifest.json']=audit._digest(self.folder/'policy_manifest.json')
        # The historical original inference layer really discarded it.
        self.controls[-1]['returned_controls'][0]['brake']=0.
        return nav

    def immediate(self):
        """Use a real native backup and production slow override as evidence."""
        from test_progressive_backup import ProgressiveBackupTests,backup,fixtures
        self.executed()
        factory=ProgressiveBackupTests();manager=factory.manager()
        manager._current_ego_speed=self.speed[0]['ego_speed']
        candidate=backup.executed_braking_rollout(manager,fixtures.native,factory.actor(-.02))
        brake=self.chosen['brake']
        brake.update(path=candidate.name,xy=candidate.waypoints.tolist(),
            geometry=candidate.path.points.tolist(),
            execution_bounds=[p.tolist() for p in candidate.execution_bounds],
            speed=candidate.command_speed,kinematic_proof=copy.deepcopy(candidate.kinematic_proof),
            backup_control=copy.deepcopy(candidate.backup_control))
        (self.folder/'agent.yaml').write_text(json.dumps(dict(trust_risk=dict(multilevel=dict(
            emergency_deceleration=manager.emergency_deceleration,response_latency=manager.response_latency)))))
        self.identity['sha256']['agent.yaml']=audit._digest(self.folder/'agent.yaml')
        self.refresh_tracking()
        return brake

    def actual_ticks(self,lateral_end=0.):
        """Actual body poses at every held 50ms step after decision 8."""
        for index in range(1,5):
            ego=dict(x=.05*index,y=lateral_end*index/4.,yaw=0.,ex=.5,ey=.2,speed=1.)
            ego['transform']={key:ego[key] for key in ('x','y','yaw')}
            self.scene.append(dict(frame=108+index,t=1.+.05*index,ego=ego))
            held=copy.deepcopy(self.controls[-1])
            held.update(step=8+index,frame=108+index,provider='HELD_PREVIOUS',
                        computed_provider='HELD_PREVIOUS')
            self.controls.append(held)

    def nominal_handoff(self):
        from test_progressive_handoff import NominalExecutionTests,nominal_execution_candidate,native
        self.geometric()
        row,control,speed,nav=self.append(gate='handoff',original=0)
        self.predictions[-1]['context']['ego_pose']=dict(x=.2,y=0.,yaw=0.)
        self.scene[-1]['ego'].update(x=.2,y=0.,yaw=0.,transform=dict(x=.2,y=0.,yaw=0.))
        for index in range(1,4):
            pose=dict(x=.05*index,y=0.,yaw=0.)
            self.scene.append(dict(frame=108+index,t=1.+.05*index,
                ego=dict(pose,ex=.5,ey=.2,speed=1.,transform=pose.copy())))
            held=copy.deepcopy(self.controls[1]);held.update(step=8+index,frame=108+index,
                provider='HELD_PREVIOUS',computed_provider='HELD_PREVIOUS')
            self.controls.append(held)
        self.controls.sort(key=lambda r:r['step'])
        manager,_=NominalExecutionTests().fixture(curvature=.07,speed=1.,target=1.)
        physics=self.navigation[0]['own_physics'];curve=physics['steering_curve_kmh']
        manager._progressive_execution_physics=(physics['wheelbase_m'],physics['maximum_steer_angle_rad'],curve)
        scale=float(np.interp(3.6,[p[0] for p in curve],[p[1] for p in curve]))
        manager._nominal_steer=__import__('math').atan(physics['wheelbase_m']*manager._nominal_curvature)/(physics['maximum_steer_angle_rad']*scale)
        path=native.PathCandidate('keep',native.curvature_path(np.linspace(1.,10.,10),manager._nominal_curvature))
        path.nominal_speed=1.
        selected=manager._combine_path_profile(path,native.MotionProfile('cruise','cruise',1.))
        candidate=nominal_execution_candidate(manager,native,selected,manager._current_ego_actor)
        assert candidate is not None
        item=copy.deepcopy(self.chosen)
        item.update(path=candidate.name,xy=candidate.waypoints.tolist(),geometry=candidate.path.points.tolist(),
            execution_bounds=[p.tolist() for p in candidate.execution_bounds],speed=candidate.command_speed,
            kinematic_proof=copy.deepcopy(candidate.kinematic_proof))
        brake=item['brake'];brake['backup_control']['steer']=0.
        brake['kinematic_proof'].update(prior_applied_steer=0.,curvature=0.)
        brake['kinematic_proof']['steering_mapping'].update(normalized_steer=0.,curvature_inv_m=0.)
        row.update(level=0,trigger_level=2,final=selected.name,xy=selected.waypoints.tolist(),
            native=selected.name,native_xy=selected.waypoints.tolist(),native_geometry=selected.path.points.tolist(),
            native_execution_bounds=[p.tolist() for p in selected.execution_bounds],candidates=[])
        row['handoff']=dict(execution_source=audit.NOMINAL_EXECUTION_SOURCE,candidate=item,alignment=dict(ok=True),
            nominal_execution=copy.deepcopy(candidate.nominal_execution_proof),
            actual_selected_execution_bounds=[p.tolist() for p in selected.execution_bounds])
        speed['decision']['level']=0;speed['input_waypoints']=[[x,-y] for x,y in row['xy']]
        nav.pop('execution_controller');nav.pop('progressive_control')
        nav.update(authority='NAV_PP_V1',nominal_steer=manager._nominal_steer,
            executable_nominal_curvature=manager._nominal_curvature,applied_steer=manager._nominal_steer,
            longitudinal_unchanged=True)
        control['returned_controls'][0]['steer']=manager._nominal_steer
        speed['returned_control']={k:control['returned_controls'][0][k] for k in ('steer','throttle','brake')}
        for name in ('handoff.py',):
            source=Path(__file__).resolve().parent/'variants/progressive_l2/l2_field'/name
            shutil.copyfile(str(source),str(self.folder/'l2_field'/name))
            self.identity['sha256']['l2_field/'+name]=audit._digest(self.folder/'l2_field'/name)
        (self.folder/'agent.yaml').write_text(json.dumps(dict(trust_risk=dict(multilevel=dict(
            comfortable_deceleration=manager.comfortable_deceleration,response_latency=manager.response_latency)))))
        self.identity['sha256']['agent.yaml']=audit._digest(self.folder/'agent.yaml')
        self.refresh_tracking()
        speed['decision'].update(control_mode='cruise',physical_execution=True)
        speed.update(trust_risk_enabled=True,trust_risk_control_mode='cruise')
        nav.update(original_throttle=nav['throttle'],original_brake=nav['brake'])
        nav['native_command_postprocess']=self.execution.normalize_control(dict(steer=nav['applied_steer'],
            throttle=nav['throttle'],brake=nav['brake']),dict(decision_active=True,control_mode='cruise',physical_execution=True))['proof']
        return row,item,nav,control,speed

    def public_reference(self):
        row=self.frames[0]
        row.update(published_reference=[[0.,.5],[0.,1.]],
            reference=[[0.,.5],[0.,1.],[0.,1.25],[0.,1.5]],
            terminal_map_support=dict(method='unique_nonjunction_public_lane_endpoint_continuation_v1',
                extended=True,reason='public_lane_ended',remaining_m=1.,projected_remaining_m=1.,
                trigger_remaining_m=16.,maximum_extension_m=15.,step_m=.25,extension_arc_m=.5,
                published_endpoint_world=[1.,0.,0.],appended_world=[[1.25,0.],[1.5,0.]],
                waypoint_lane_keys=[[34,0,-3],[34,0,-3]],anchor_lane_key=[34,0,-3],
                reference_endpoint_error_m=0.,reference_endpoint_direction_dot=1.,
                anchor_error_m=0.,anchor_direction_dot=1.,
                inputs='published_world_route_own_transform_public_map_only',
                scope='spatial_map_support_not_new_navigation_or_prediction_horizon'))
        (self.folder/'navigation_route.json').write_text(json.dumps(dict(route=[
            dict(x=0.,y=0.,z=0.),dict(x=1.,y=0.,z=0.)])))
        source=Path(__file__).resolve().parent/'variants/progressive_l2/l2_field/public_map_reference.py'
        shutil.copyfile(str(source),str(self.folder/'l2_field/public_map_reference.py'))
        for name in ('navigation_route.json','l2_field/public_map_reference.py'):
            self.identity['sha256'][name]=audit._digest(self.folder/name)
        return row

    def recovered_public_reference(self):
        import carla
        from test_progressive_backup import ProgressiveBackupTests
        from variants.progressive_l2.l2_field.public_map_reference import recover_terminal_reference
        row=self.public_reference();row.pop('terminal_map_support')
        world=np.array([[-20.,0.,0.],[-20.,0.,0.],[0.,0.,0.],[1.,0.,0.]])
        transform=carla.Transform(carla.Location(x=1.),carla.Rotation())
        manager=ProgressiveBackupTests().manager()
        chain=[SimpleNamespace(transform=carla.Transform(carla.Location(x=1.+.25*index),carla.Rotation()),
            lane_type=1,is_junction=False,road_id=34,section_id=0,lane_id=-3) for index in range(65)]
        for index,waypoint in enumerate(chain):
            waypoint.next=lambda distance,index=index:chain[index+1:index+2]
        road=SimpleNamespace(get_waypoint=lambda location,project_to_road=False:chain[0])
        reference,proof=recover_terminal_reference(world,transform,road,manager._world_to_local)
        assert proof['recovered']
        row.update(published_reference=[],reference=reference.tolist(),terminal_reference_recovery=proof,
                   terminal_map_support=copy.deepcopy(proof['map_extension']))
        pose=dict(x=1.,y=0.,yaw=0.,z=0.,pitch=0.,roll=0.)
        self.predictions[0]['context']['ego_pose']=pose
        self.scene[0]['ego'].update(x=1.,transform=dict(x=1.,y=0.,yaw=0.))
        scale=np.array([111324.60662786,111319.490945]);mean=np.zeros(2)
        gps=np.column_stack((-world[:,1],world[:,0]))/scale+mean
        document=dict(accepted=True,gps_scope='native_interpolation_public_route',
            gps_route=[dict(lat=p[0],lon=p[1]) for p in gps],
            route=[dict(x=p[0],y=p[1],z=p[2]) for p in world])
        (self.folder/'navigation_route.json').write_text(json.dumps(document))
        route_hash=audit._digest(self.folder/'navigation_route.json')
        self.identity['sha256']['navigation_route.json']=route_hash
        (self.folder/'navigation_control.py').write_text('# staged shared NAV source fixture\n')
        self.identity['sha256']['navigation_control.py']=audit._digest(self.folder/'navigation_control.py')
        (self.folder/'M2_C1_navigation_control.identity.json').write_text(json.dumps(
            dict(version='NAV_PP_V1',route_sha256=route_hash,points=len(gps))))
        raw=(gps-mean)*scale;keep=[0]
        for index in range(1,len(raw)):
            if np.linalg.norm(raw[index]-raw[keep[-1]])>1e-4:keep.append(index)
        points=raw[keep]
        row['terminal_reference_navigation']=dict(contract='same_frame_exhausted_public_navigation_v1',
            source='bound Navigation object + installed route_planner conversion',provider_bound=True,
            scope='runtime_current_NAV_state; not_independent_raw_GNSS_remeasurement',
            requested_step=row['step'],observed_step=row['step'],points_navigation_xy=points.tolist(),
            points_sha256=audit._road_array_hash(points),position_navigation_xy=points[-1].tolist(),
            rotation_navigation_local_to_navigation_xy=[[-1.,0.],[0.,-1.]],
            gps_conversion_mean=mean.tolist(),gps_conversion_scale=scale.tolist(),
            published_route_file_sha256=route_hash,remaining_m=0.,maximum_exhausted_support_m=.1)
        return row

    def road_horizon(self,record=None):
        from variants.progressive_l2.l2_field.road_horizon import execution_road_prefix
        record=self.chosen if record is None else record
        prefix,proof=execution_road_prefix(audit._candidate(record),.2)
        record['road'].setdefault('reason','sampled_driving_and_boundaries')
        record['full_geometry_road']=copy.deepcopy(record['road'])
        record['road_horizon']=proof;record['road_points']=prefix.tolist()
        record['road'].update(scope=proof['scope'],road_points_sha256=proof['road_points_sha256'])
        source=Path(__file__).resolve().parent/'variants/progressive_l2/l2_field/road_horizon.py'
        shutil.copyfile(str(source),str(self.folder/'l2_field/road_horizon.py'))
        self.identity['sha256']['l2_field/road_horizon.py']=audit._digest(self.folder/'l2_field/road_horizon.py')
        return record

    def driving_surface(self,mode='clear',brake_curve=False):
        import carla
        from test_progressive_backup import ProgressiveBackupTests,fixtures
        from team_code.trustrisk.road_policy import validate_road as native_validate
        from variants.progressive_l2.l2_field.driving_surface import certify_driving_surface
        tracking=Path(__file__).resolve().parent/'variants/progressive_l2/l2_field/tracking.py'
        shutil.copyfile(str(tracking),str(self.folder/'l2_field/tracking.py'))
        self.identity['sha256']['l2_field/tracking.py']=audit._digest(self.folder/'l2_field/tracking.py')
        if brake_curve:
            station=np.arange(.01,2.001,.01)
            circle=lambda s:np.column_stack((1.-np.cos(s),np.sin(s)))
            brake=self.chosen['brake'];brake['geometry']=circle(station).tolist()
            brake['xy']=circle(np.full(10,.1)).tolist()
            brake['execution_bounds']=[circle(np.full(10,s)).tolist() for s in (.1,.15)]
            self.recertify()
        self.refresh_tracking()
        class SurfaceMap:
            def get_waypoint(self,location,project_to_road=False):
                missing=(mode=='outside_corner' and location.x<-.45 and location.y<-.15
                         or mode in ('side_hole','origin_tracking_clip') and location.y>.24
                         or mode=='future_tracking_clip' and location.y>.24 and location.x>1.)
                if missing:return None
                waypoint=SimpleNamespace(road_id=1,section_id=0,lane_id=-1,
                    lane_type=carla.LaneType.Driving,lane_width=3.5,
                    is_junction=bool(mode=='mixed_junction' and location.x>.75),
                    transform=carla.Transform(carla.Location(x=location.x,z=1. if mode=='height' else 0.),carla.Rotation()))
                waypoint.get_left_lane=lambda:None;waypoint.get_right_lane=lambda:None
                return waypoint
        road_map=SurfaceMap();contexts={r['context']['step']:r['context'] for r in self.predictions}
        for row in self.frames:
            if row['field_built'] or row['gate'] in ('selected','handoff','field_emergency'):
                row['physical_body_driving_surface_required']=True
                row['driving_surface_contract']=audit.DRIVING_SURFACE_CONTRACT
            row.setdefault('physical_ego_extent',list(row['ego_extent']))
            if row['gate']=='selected':
                record=next(r for r in row['candidates'] if r.get('gate')=='accepted' and r['path']==row['final'])
                records=[record,record['brake']]
            elif row['gate']=='handoff':
                record=row['handoff']['candidate'];records=[record,record['brake']]
            elif row['gate']=='field_emergency':records=[row['emergency_candidate']]
            else:continue
            pose=contexts[row['step']]['ego_pose']
            rotation=carla.Rotation(yaw=pose['yaw'],pitch=pose.get('pitch',0.),roll=pose.get('roll',0.))
            # Keep this fixture's already-observed double pose (e.g. x=.2)
            # rather than silently replacing it by a new float32 Location.
            transform=SimpleNamespace(location=SimpleNamespace(x=pose['x'],y=pose['y'],z=pose.get('z',0.)),
                get_forward_vector=rotation.get_forward_vector,get_right_vector=rotation.get_right_vector)
            manager=ProgressiveBackupTests().manager();manager.planner_dt=row['dt']
            manager._current_timestamp=row['now'];manager._road_validation_context=(road_map,transform)
            manager._ego_extent=lambda:row['physical_ego_extent']
            actor=SimpleNamespace(get_transform=lambda:transform,get_world=lambda:SimpleNamespace(get_map=lambda:road_map))
            for record in records:
                self.road_horizon(record)
                record['driving_surface']=certify_driving_surface(manager,audit._candidate(record),actor,row['ego_extent'])
                # The actual mother really misses the synthetic outer-corner
                # hole: its front/mid/rear centre stations remain Driving.
                if mode=='outside_corner':
                    assert native_validate(manager,np.asarray(record['xy']),actor)['ok']
        policy=Path(__file__).resolve().parent/'variants/progressive_l2'
        for name in ('l2_field/driving_surface.py','l2_field/junction_road.py','l2_field/bypass.py',
                     'l2_field/risk_planner.py','policy_manifest.json'):
            shutil.copyfile(str(policy/name),str(self.folder/name))
            self.identity['sha256'][name]=audit._digest(self.folder/name)
        # This fixture exercises the archived P17 surface contract. New
        # first-command evidence has a separate complete fixture below.
        risk=self.folder/'l2_field/risk_planner.py'
        risk.write_text(risk.read_text().replace('ACTUAL_COMMAND_PREFIX_REQUIRED = True',
                                               'ACTUAL_COMMAND_PREFIX_REQUIRED = False')
                        .replace('CONTROL_PREVIEW_RANKING_REQUIRED = True','CONTROL_PREVIEW_RANKING_REQUIRED = False'))
        self.identity['sha256']['l2_field/risk_planner.py']=audit._digest(risk)
        if self.identity.get('execution_controller')!=audit.EXECUTION_CONTROLLER:
            manifest=self.folder/'policy_manifest.json';document=json.loads(manifest.read_text())
            document.pop('native_command_postprocess',None)
            if self.identity.get('execution_controller') is None:document.pop('execution_controller',None)
            else:document['execution_controller']=self.identity['execution_controller']
            manifest.write_text(json.dumps(document));self.identity['sha256'][manifest.name]=audit._digest(manifest)
        self.archived_without_corridor()
        return self.chosen

    def surface_component(self,record=None,role='physical'):
        record=self.chosen if record is None else record
        return record['driving_surface'][role]

    def execution_prefix(self,target_speed=None):
        """Complete causal own-state/installation/control/road/contact evidence."""
        import carla
        from test_progressive_backup import ProgressiveBackupTests
        from variants.progressive_l2.l2_field import execution_prefix as ep
        from variants.progressive_l2.l2_field.prefix_contact import certify_prefix_contact
        from variants.progressive_l2.l2_field.risk_planner import prefix_support_bounds
        self.geometric()
        if target_speed is not None:
            self.chosen['speed']=target_speed;self.frames[0]['speed']=target_speed
            self.speed[0]['command_speed_mps']=target_speed
            self.navigation[0]['progressive_control']['request']['target_speed_mps']=target_speed
            self.recompute_geometric()
        self.actual_ticks();self.driving_surface()
        row=self.frames[0];pose=carla.Transform(carla.Location(),carla.Rotation())
        physics=self.navigation[0]['own_physics'];cached=(physics['wheelbase_m'],physics['maximum_steer_angle_rad'],physics['steering_curve_kmh'])
        wheels=[SimpleNamespace(position=SimpleNamespace(x=x*100.,y=y*100.,z=30.),
            max_steer_angle=__import__('math').degrees(physics['maximum_steer_angle_rad']) if i<2 else 0.)
            for i,(x,y) in enumerate(((1.4,-.8),(1.4,.8),(-1.3,-.8),(-1.3,.8)))]
        physical=SimpleNamespace(wheels=wheels,steering_curve=[SimpleNamespace(x=x,y=y) for x,y in cached[2]])
        class Road:
            maximum_x=float('inf')
            def get_waypoint(self,location,project_to_road=False):
                if location.x>self.maximum_x:return None
                waypoint=SimpleNamespace(road_id=1,section_id=0,lane_id=-1,lane_type=carla.LaneType.Driving,
                    lane_width=3.5,is_junction=False,transform=carla.Transform(carla.Location(x=location.x,y=location.y),carla.Rotation()))
                waypoint.get_left_lane=lambda:None;waypoint.get_right_lane=lambda:None
                return waypoint
        road=Road();snapshot=SimpleNamespace(frame=108,timestamp=SimpleNamespace(elapsed_seconds=1.))
        actor=SimpleNamespace(id=7,type_id='vehicle.test',get_transform=lambda:pose,get_physics_control=lambda:physical,
            get_control=lambda:SimpleNamespace(throttle=self.controls[0]['returned_controls'][0]['throttle']),
            get_velocity=lambda:SimpleNamespace(x=1.,y=0.,z=0.),get_angular_velocity=lambda:SimpleNamespace(x=0.,y=0.,z=0.),
            get_world=lambda:SimpleNamespace(id=1,get_snapshot=lambda:snapshot,get_map=lambda:road))
        geometry=ep.capture_execution_geometry(actor,cached,108,1.)
        manager=ProgressiveBackupTests().manager();manager._current_timestamp=1.;manager._current_ego_speed=1.
        manager._ego_extent=lambda:row['physical_ego_extent'];manager._progressive_execution_physics=cached
        manager._progressive_execution_geometry=geometry;manager._road_validation_context=(road,pose)
        row.update(actual_command_prefix_required=True,execution_prefix_contract=audit.EXECUTION_PREFIX_CONTRACT)
        seed=ep.execution_prefix_roi(manager,actor,row['ego_extent'],8)
        row['prefix_roi_seed']=seed;row['roi_bounds']=seed['bounds']
        control=dict(kind='prepared_'+self.execution.VERSION,**copy.deepcopy(self.navigation[0]['progressive_control']))
        field=self.Field(row['tracks'],.2)
        for record,prepared in ((self.chosen,control),(self.chosen['brake'],dict(kind='exact_brake',command=self.chosen['brake']['backup_control']))):
            candidate=audit._candidate(record);candidate.backup_control=record.get('backup_control')
            candidate.command_speed=record['speed']
            proof=ep.certify_execution_prefix(manager,candidate,actor,row['ego_extent'],prepared,8)
            assert proof['model'] is not None,proof
            proof['contact']=certify_prefix_contact(field,proof['model'],row['ego_extent'])
            required=prefix_support_bounds(proof['model'],row['ego_extent'])
            proof['roi_support']=dict(ok=True,method='full_tracking_body_and_prefix_error_AABB_contained_in_assembled_field_ROI',
                required_bounds=required,field_bounds=row['roi_bounds'],full_tracking_extent=row['ego_extent'],all_existing_fused_forecasts_preserved=True)
            proof['ok']=proof['road']['ok'] and proof['contact']['ok']
            assert proof['ok'],proof
            record['execution_prefix']=proof
        self.navigation_identity['execution_geometry']=geometry
        (self.folder/'M2_C1_navigation_control.identity.json').write_text(json.dumps(self.navigation_identity))
        proof=self.chosen['execution_prefix'];actual=self.controls[1]['returned_controls'][0]
        self.navigation[0]['execution_prefix_control_binding']=dict(kind=control['kind'],step=8,
            model_input_sha256=proof['model']['input_sha256'],matched=True,
            actual_control={key:actual[key] for key in ('steer','throttle','brake')})
        for scene in self.scene:
            scene['ego'].update(id=7,type_id='vehicle.test',velocity_world=dict(x=1.,y=0.,z=0.),
                angular_velocity_degrees_per_s=dict(x=0.,y=0.,z=0.))
            scene['ego']['transform'].update(z=0.,pitch=0.,roll=0.)
        self.predictions[0]['context']['ego_pose'].update(z=0.,pitch=0.,roll=0.)
        policy=Path(__file__).resolve().parent/'variants/progressive_l2'
        for name in ('l2_field/execution_prefix.py','l2_field/prefix_contact.py','l2_field/risk_planner.py','policy_manifest.json'):
            shutil.copyfile(str(policy/name),str(self.folder/name));self.identity['sha256'][name]=audit._digest(self.folder/name)
        risk=self.folder/'l2_field/risk_planner.py'
        risk.write_text(risk.read_text().replace('CONTROL_PREVIEW_RANKING_REQUIRED = True','CONTROL_PREVIEW_RANKING_REQUIRED = False'))
        self.identity['sha256']['l2_field/risk_planner.py']=audit._digest(risk)
        (self.folder/'scene_geometry.py').write_text('# exact-frame snapshot own velocity/angular observations fixture\n')
        self.identity['sha256']['scene_geometry.py']=audit._digest(self.folder/'scene_geometry.py')
        self._prefix_fixture=(manager,actor,road)
        self.archived_without_corridor()
        return proof

    def control_preview(self,modes=('clear',),hard_rejections=0):
        from variants.progressive_l2.l2_field import control_preview as cp
        self.execution_prefix();manager,actor,road=self._prefix_fixture
        row=self.frames[0];template=copy.deepcopy(self.chosen);items=[];attempted=[]
        for index in range(hard_rejections):
            items.append(dict(path='hard_rejected_'+str(index),xy=copy.deepcopy(template['xy']),speed=1.,shift=0.,
                mean=0.,peak=0.,progress_m=-index/1.5,corridor=dict(cost=0.),cost=float(index),
                gate='contact',rejection=dict(ok=False,reason='fixture_occupied')))
        reason=None;chosen=None
        for mode in modes:
            index=len(items);item=copy.deepcopy(template)
            item.update(gate='certified',shift=0.,mean=0.,peak=0.,progress_m=-index/1.5,corridor=dict(cost=0.),cost=float(index))
            # Each preview uses exactly the original .2s preparation receipt.
            if mode=='unavailable':
                proof=dict(contract=cp.CONTRACT,available=False,ok=False,reason='control_preview_unavailable',detail='fixture unavailable')
            else:
                road.maximum_x=.85 if mode=='outside' else float('inf')
                for name in ('_progressive_execution_prefix_road_cache',):
                    if hasattr(manager,name):delattr(manager,name)
                proof=cp.certify_control_preview(manager,actor,item['execution_prefix'])
                assert proof['available'] and proof['ok']==(mode=='clear'),proof
            item['control_preview']=proof;items.append(item);attempted.append(index)
            if not proof['available']:reason='unavailable_first_core_fallback';chosen=attempted[0];break
            if proof['ok']:reason='first_preview_pass';chosen=index;break
            if len(attempted)==19:reason='budget_exhausted_first_core_fallback';chosen=attempted[0];break
        if reason is None:
            reason='pool_exhausted_first_core_fallback' if attempted else 'no_core_safe_candidate'
            chosen=attempted[0] if attempted else None
        if chosen is not None:
            items[chosen]['gate']='accepted';row['selected_candidate_index']=chosen
            row['remote_geometry_fallback']=not items[chosen]['full_geometry_road']['ok']
            self.chosen=items[chosen]
        else:
            row.update(gate='field_emergency',level=3)
            row['emergency_candidate']=copy.deepcopy(template['brake'])
            actual=self.controls[1]['returned_controls'][0]
            actual.update(steer=template['brake']['backup_control']['steer'],throttle=0.,brake=1.)
            for control in self.controls[2:]:control['returned_controls']=copy.deepcopy(self.controls[1]['returned_controls'])
            self.navigation[0].pop('progressive_control');self.navigation[0].pop('execution_controller')
            self.navigation[0].update(authority='SELECTED_BRAKE_STEER',applied_steer=actual['steer'],throttle=0.,brake=1.,longitudinal_unchanged=True)
            self.speed[0]['returned_control']={k:actual[k] for k in ('steer','throttle','brake')}
            self.speed[0]['command_speed_mps']=0.;self.speed[0]['decision']['level']=3
            row.update(speed=0.,final=template['brake']['path'],xy=copy.deepcopy(template['brake']['xy']))
            self.speed[0]['input_waypoints']=[[x,-y] for x,y in row['xy']]
            b=row['emergency_candidate']['execution_prefix']
            self.navigation[0]['execution_prefix_control_binding']=dict(kind='exact_brake',step=8,
                model_input_sha256=b['model']['input_sha256'],matched=True,actual_control=self.speed[0]['returned_control'])
            self.speed[0]['decision'].update(control_mode='emergency_brake',physical_execution=True)
            self.speed[0]['trust_risk_control_mode']='emergency_brake'
            self.navigation[0].update(original_steer=actual['steer'],original_throttle=0.,original_brake=1.)
            self.navigation[0]['native_command_postprocess']=self.execution.normalize_control(
                self.speed[0]['returned_control'],dict(decision_active=True,control_mode='emergency_brake',physical_execution=True))['proof']
        row['candidates']=items
        row.update(control_preview_ranking_required=True,control_preview_contract=cp.CONTRACT)
        row['control_preview_selection']=dict(contract=cp.CONTRACT,maximum_attempts=19,attempted_indices=attempted,
            first_core_safe_index=attempted[0] if attempted else None,selected_index=chosen,reason=reason,
            selected_preview_ok=bool(chosen is not None and items[chosen]['control_preview']['ok']),
            core_evaluated_count=len(items),core_safe_count=len(attempted),preview_attempts=len(attempted))
        policy=Path(__file__).resolve().parent/'variants/progressive_l2'
        for name in ('l2_field/control_preview.py','l2_field/risk_planner.py','policy_manifest.json'):
            shutil.copyfile(str(policy/name),str(self.folder/name));self.identity['sha256'][name]=audit._digest(self.folder/name)
        self.archived_without_corridor()
        return row

    def route_corridor(self,road_end=90.,reject_moving=False):
        from variants.progressive_l2.l2_field.route_corridor import RouteCorridor
        row=self.control_preview(() if reject_moving else ('clear',))
        self.public_reference()
        policy=Path(__file__).resolve().parent/'variants/progressive_l2'
        for name in ('l2_field/route_corridor.py','l2_field/risk_planner.py','policy_manifest.json'):
            shutil.copyfile(str(policy/name),str(self.folder/name))
            self.identity['sha256'][name]=audit._digest(self.folder/name)
        xml=corridor_xml().replace('x="0" y="0"','x="-5" y="8.75"').replace('length="100"','length="%s"'%(road_end+5.))
        (self.folder/'Town05_geometry.xodr').write_text(xml)
        map_hash=audit._digest(self.folder/'Town05_geometry.xodr')
        (self.folder/'site.json').write_text(json.dumps(dict(opendrive_sha256=map_hash)))
        route=self.folder/'navigation_route.json';value=json.loads(route.read_text())
        value.update(accepted=True,map_sha256=map_hash);route.write_text(json.dumps(value))
        for name in ('Town05_geometry.xodr','site.json','navigation_route.json'):
            self.identity['sha256'][name]=audit._digest(self.folder/name)
        corridor=RouteCorridor.from_files(route,self.folder/'Town05_geometry.xodr')
        row.update(route_corridor_required=True,route_corridor_contract=audit.ROUTE_CORRIDOR_CONTRACT,
                   route_corridor_context=corridor.context)
        manager,actor,_=self._prefix_fixture
        brake=row['emergency_candidate'] if reject_moving else self.chosen['brake']
        for item in (self.chosen,brake):
            item['route_corridor']=corridor.certify(manager,actor,item['driving_surface'],item['execution_prefix'])
            assert item['route_corridor']['physical'] is not None,item['route_corridor'].get('detail')
        if reject_moving:
            self.chosen.pop('brake')
            self.chosen.update(gate='route_corridor',cost=0.,corridor=dict(cost=0.),shift=0.,mean=0.,peak=0.,progress_m=0.)
            row['candidates'].append(self.chosen)
            row['control_preview_selection']['core_evaluated_count']=1
        return row

    def junction_road(self,wrapped=False,null_gap=False):
        from types import MethodType,FunctionType
        from test_progressive_junction_road import JunctionRoadTests,Transform,validate_road,native_validate
        from test_progressive_backup import fixtures
        record=self.road_horizon()
        manager,actor,_,reference=JunctionRoadTests().fixture()
        manager._local_to_world=MethodType(fixtures.native.MultiLevelDecisionManager._local_to_world,manager)
        if null_gap:
            class GapMap:
                # A raw null strip lies inside the permitted neighbouring
                # Driving footprint. Non-null map results are never changed.
                def get_waypoint(self,location,project_to_road=False):
                    missing=abs(location.y)<.1 and (null_gap!='body' or .8<abs(location.x)<1.2)
                    if not project_to_road and missing:return None
                    def waypoint(identifier):
                        value=SimpleNamespace(road_id=34,section_id=0,lane_id=identifier,
                            lane_type='Driving',is_junction=False,lane_width=3.5,
                            transform=Transform(location.x,-1.5 if identifier==-3 else 1.5),
                            left_lane_marking=SimpleNamespace(type='broken'),
                            right_lane_marking=SimpleNamespace(type='broken'))
                        value.get_left_lane=lambda:waypoint(-3) if identifier==-2 else None
                        value.get_right_lane=lambda:waypoint(-2) if identifier==-3 else None
                        return value
                    return waypoint(-3 if location.y<=0. else -2)
            road_map=GapMap();pose=actor.get_transform()
            manager._road_validation_context=(road_map,pose)
            actor.get_world=lambda:SimpleNamespace(get_map=lambda:road_map)
            manager._lane_boundary_allows=lambda wp,side:(True,dict(type='broken',lane_change='both',
                allowed=True,reason='test_legal_neighbour_gap'))
            manager._adjacent_lane_valid=lambda wp,other,side:(other is not None,'ok' if other else 'missing',other)
        native_check=native_validate
        if wrapped:
            from variants.progressive_l2.l2_field import bypass
            # Use the real frozen wrapper's code/globals and close over the
            # unchanged mother; avoid running unrelated bypass installation.
            code=next(code for code in bypass.install.__code__.co_consts
                      if isinstance(code,type(bypass.install.__code__)) and code.co_name=='check_road')
            cell=(lambda value:lambda:value)(native_validate).__closure__[0]
            native_check=FunctionType(code,vars(bypass),'check_road',None,(cell,))
        source=Path(__file__).resolve().parent/'variants/progressive_l2/l2_field/bypass.py'
        shutil.copyfile(str(source),str(self.folder/'l2_field/bypass.py'))
        self.identity['sha256']['l2_field/bypass.py']=audit._digest(self.folder/'l2_field/bypass.py')
        self.frames[0]['reference']=reference.tolist()
        used=list(manager._ego_extent())
        def check(points):
            native=native_check(manager,np.asarray(points),actor)
            derived=validate_road(manager,np.asarray(points),actor,reference,native_validate=native_check)
            derived.update(execution_extent_used=used,tracking_extent_requested=self.frames[0]['ego_extent'])
            return native,derived
        record['native_road'],record['road']=check(record['road_points'])
        record['road'].update(scope=record['road_horizon']['scope'],
            road_points_sha256=record['road_horizon']['road_points_sha256'])
        record['native_nominal_road'],record['nominal_road']=check(record['xy'])
        checked=[check(p) for p in record['execution_bounds']]
        record['native_execution_bounds_road']=[r[0] for r in checked]
        record['execution_bounds_road']=[r[1] for r in checked]
        if null_gap:
            record['native_full_geometry_road'],record['full_geometry_road']=check(record['geometry'])
        else:
            record['full_geometry_road']=native_check(manager,np.array(record['geometry']),actor)
            record['native_full_geometry_road']=copy.deepcopy(record['full_geometry_road'])
        source=Path(__file__).resolve().parent/'variants/progressive_l2/l2_field/junction_road.py'
        shutil.copyfile(str(source),str(self.folder/'l2_field/junction_road.py'))
        self.identity['sha256']['l2_field/junction_road.py']=audit._digest(self.folder/'l2_field/junction_road.py')
        return record


class ProgressiveAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.evidence=Evidence(self.temp.name)

    def assert_failed(self, result, key):
        self.assertFalse(result['checks'][key],result)

    def test_corridor_query_reconstruction_uses_complete_physical_and_41_bank_body_grids(self):
        e=self.evidence;e.execution_prefix();row=e.frames[0];item=e.chosen
        pose=e.predictions[0]['context']['ego_pose'];model=e.loader.__globals__['_model']
        full=list(audit._corridor_physical_queries(row,item,pose,model))
        self.assertEqual(len(full),item['driving_surface']['physical']['poses_planned'])
        self.assertTrue(all(audit._proof_equal(body,metadata) for (_,metadata),body in
            zip(full,item['driving_surface']['physical']['body_checks'])))
        prefix=list(audit._corridor_prefix_queries(row,item['execution_prefix']))
        self.assertEqual(len(prefix),41)
        self.assertTrue(all(audit._proof_equal(body,metadata) for (_,metadata),body in
            zip(prefix,item['execution_prefix']['road']['body_checks'])))

    def test_p21_verified_motion_and_backup_rebuild_both_full_corridor_samplers(self):
        e=self.evidence;e.route_corridor()
        result=e.run();self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        summary=result['progressive']['route_corridor_summary']
        self.assertEqual(summary['contexts'][0]['allowed_lane_keys'],[[1,0,-3],[1,0,-2]])
        self.assertEqual((summary['selected_certificates'],summary['advisory_backup_certificates']),(1,1))
        self.assertEqual(summary['prefix']['poses_checked'],82)
        self.assertEqual(summary['physical']['ok'],2)

    def test_p21_truthful_corridor_failure_cannot_reach_selection_or_preview(self):
        e=self.evidence;e.route_corridor(road_end=1.5)
        proof=e.chosen['route_corridor'];self.assertFalse(proof['physical']['ok'])
        self.assertTrue(proof['prefix']['ok']);self.assertTrue(e.chosen['brake']['route_corridor']['ok'])
        result=e.run()
        self.assert_failed(result,'route_corridor_rebuilt');self.assert_failed(result,'control_preview_ranking_rebuilt')
        self.assertEqual(result['progressive']['route_corridor_summary']['selected_false'],1)

    def test_p21_rejected_candidate_bypasses_preview_and_emergency_retains_own_certificate(self):
        e=self.evidence;row=e.route_corridor(road_end=1.5,reject_moving=True)
        result=e.run();self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        summary=result['progressive']['route_corridor_summary']
        self.assertEqual((summary['evaluated_candidate_false'],summary['actual_emergency_certificates']),(1,1))
        self.assertEqual(row['control_preview_selection']['preview_attempts'],0)
        failure=e.chosen['route_corridor']['physical']['failure']
        failure['membership']['driving_lane_keys_on_route_roads']=[[1,0,-3]]
        self.assert_failed(e.run(),'route_corridor_rebuilt')

    def test_p21_staged_policy_cannot_omit_its_route_helper_or_selected_certificate(self):
        e=self.evidence;e.route_corridor()
        missing=e.chosen.pop('route_corridor')
        self.assert_failed(e.run(),'route_corridor_rebuilt')
        e.chosen['route_corridor']=missing
        del e.identity['sha256']['l2_field/route_corridor.py']
        self.assert_failed(e.run(),'route_corridor_rebuilt')

    def test_complete_causal_prefix_rebuild_and_four_actual_response_ticks(self):
        e=self.evidence;e.execution_prefix();result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        p=result['progressive'];self.assertTrue(p['execution_prefix_required'])
        self.assertEqual(p['execution_prefix_summary']['selected_certificates'],1)
        self.assertEqual(p['execution_prefix_summary']['advisory_backup_certificates'],1)
        self.assertEqual(p['prior_execution_prefix_hull']['checked_ticks'],4)
        self.assertFalse(p['execution_prefix_summary']['dynamics_guarantee'])
        summary=p['execution_prefix_summary']
        self.assertEqual(summary['branch_count_histogram'],{'30':0,'40':2})
        self.assertIsNone(summary['branches'])
        self.assertEqual(summary['model_contract'],audit.CARRYOVER_MODEL_CONTRACT)
        self.assertEqual(summary['longitudinal_response_contract'],audit.CARRYOVER_RESPONSE_CONTRACT)
        self.assertEqual([record['prior_applied_throttle'] for record in p['execution_prefix_rebuilt']],[.2,.2])

    def test_prefix_carryover_rejects_missing_previous_throttle_on_advisory_backup(self):
        e=self.evidence;e.execution_prefix()
        e.chosen['brake']['execution_prefix']['model']['request'].pop('prior_applied_throttle')
        self.assert_failed(e.run(),'execution_prefix_rebuilt')

    def test_prefix_carryover_cannot_silently_drop_the_manifest_opt_in(self):
        e=self.evidence;e.execution_prefix()
        path=e.folder/'policy_manifest.json';manifest=json.loads(path.read_text())
        manifest.pop('longitudinal_response_contract')
        path.write_text(json.dumps(manifest));e.identity['sha256']['policy_manifest.json']=audit._digest(path)
        self.assert_failed(e.run(),'execution_prefix_rebuilt')

    def test_rejected_prefix_cannot_relabel_the_prior_throttle_in_the_model(self):
        e=self.evidence;e.execution_prefix()
        rejected=copy.deepcopy(e.chosen['execution_prefix']);rejected['ok']=False
        rejected['model']['request']['prior_applied_throttle']=0.
        e.frames[0].update(nominal_execution_gate='execution_prefix',nominal_execution_rejection=rejected)
        result=e.run()
        self.assert_failed(result,'execution_prefix_rebuilt')
        self.assertIn('prior applied control', result['progressive']['errors']['execution_prefix_rebuilt'])


    def test_prefix_binding_uses_existing_actual_vehicle_control_float32_precision(self):
        e=self.evidence;e.execution_prefix(target_speed=1.54321)
        real=e.navigation[0]['execution_prefix_control_binding']['actual_control']['throttle']
        rounded=float(np.float32(real))
        self.assertGreater(abs(real-rounded),1e-9)
        self.assertLess(abs(real-rounded),1e-6)
        for control in e.controls:
            if control['step']>=8:
                values=control['returned_controls'][0]
                for key in ('steer','throttle','brake'):values[key]=float(np.float32(values[key]))
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        # A real action difference still fails the existing bound.
        e.navigation[0]['execution_prefix_control_binding']['actual_control']['throttle']+=.00001
        self.assert_failed(e.run(),'execution_prefix_rebuilt')

    def test_causal_prefix_required_source_cannot_be_removed_from_identity(self):
        e=self.evidence;e.execution_prefix();e.identity['sha256'].pop('l2_field/execution_prefix.py')
        self.assert_failed(e.run(),'execution_prefix_rebuilt')

    def test_causal_prefix_is_mandatory_on_accepted_motion_and_braking_diagnostic(self):
        for brake in (False,True):
            with tempfile.TemporaryDirectory() as folder:
                e=Evidence(folder);e.execution_prefix()
                (e.chosen['brake'] if brake else e.chosen).pop('execution_prefix')
                self.assert_failed(e.run(),'execution_prefix_rebuilt')

    def test_causal_prefix_state_step_and_raw_angular_velocity_bind_exact_observation(self):
        for mode in ('stale_step','raw_yawrate'):
            with tempfile.TemporaryDirectory() as folder:
                e=Evidence(folder);p=e.execution_prefix();own=p['own_state']
                if mode=='stale_step':own['step']+=4
                else:own['angular_velocity_world_deg_s'][2]=1.
                own['sha256']=audit._prefix_json_hash({k:v for k,v in own.items() if k!='sha256'})
                self.assert_failed(e.run(),'execution_prefix_rebuilt')

    def test_causal_prefix_geometry_offset_must_rebuild_from_real_world_wheels(self):
        e=self.evidence;p=e.execution_prefix();geometry=p['geometry']
        geometry['rear_to_actor_forward_m']+=.01
        geometry['sha256']=audit._prefix_json_hash({k:v for k,v in geometry.items() if k!='sha256'})
        e.navigation_identity['execution_geometry']=geometry
        (e.folder/'M2_C1_navigation_control.identity.json').write_text(json.dumps(e.navigation_identity))
        self.assert_failed(e.run(),'execution_prefix_rebuilt')

    def test_causal_prefix_prepared_control_cannot_differ_from_the_actual_request(self):
        e=self.evidence;p=e.execution_prefix();p['control']['result']['steer']+=.01
        self.assert_failed(e.run(),'execution_prefix_rebuilt')

    def test_causal_prefix_swept_contact_and_all_source_counts_are_rebuilt(self):
        for mode in ('ok','hypotheses'):
            with tempfile.TemporaryDirectory() as folder:
                e=Evidence(folder);p=e.execution_prefix()
                if mode=='ok':p['contact']['ok']=False
                else:p['contact']['hypotheses'].pop()
                self.assert_failed(e.run(),'execution_prefix_rebuilt')

    def test_causal_prefix_road_query_hash_counter_and_full_extent_cannot_be_forged(self):
        for mode in ('hash','counter','extent'):
            with tempfile.TemporaryDirectory() as folder:
                e=Evidence(folder);p=e.execution_prefix()['road']
                if mode=='hash':p['body_checks'][3]['query_points_sha256']='0'*64
                elif mode=='counter':p['body_checks'][3]['query_requests']-=1
                else:p['physical_extent'][1]-=.01
                self.assert_failed(e.run(),'execution_prefix_rebuilt')

    def test_causal_prefix_roi_seed_and_actual_body_support_cannot_be_shrunk(self):
        for mode in ('seed','support'):
            with tempfile.TemporaryDirectory() as folder:
                e=Evidence(folder);p=e.execution_prefix()
                if mode=='seed':e.frames[0]['prefix_roi_seed']['bound_radius_m']-=.1
                else:p['roi_support']['required_bounds'][1][0]-=.01
                self.assert_failed(e.run(),'execution_prefix_rebuilt')

    def test_actual_prefix_hull_is_separate_from_the_larger_old_tracking_tube(self):
        e=self.evidence;e.execution_prefix();ego=e.scene[-1]['ego'];ego.update(y=.06)
        ego['transform']['y']=.06
        result=e.run()
        self.assertTrue(result['checks']['execution_prefix_rebuilt'],result['progressive']['errors'])
        self.assertTrue(result['checks']['prior_execution_tube'],result['progressive']['errors'])
        self.assert_failed(result,'prior_execution_prefix_hull')
        p=result['progressive']['prior_execution_prefix_hull']
        self.assertGreater(p['maximum_outside_m'],.019)
        self.assertEqual(p['violations'][0]['actual_frame'],112)

    def test_actual_prefix_cannot_reuse_a_different_held_action_or_skip_a_response(self):
        for mode in ('command','missing_tick'):
            with tempfile.TemporaryDirectory() as folder:
                e=Evidence(folder);e.execution_prefix()
                if mode=='command':e.controls[2]['returned_controls'][0]['throttle']+=.01
                else:e.scene=[s for s in e.scene if s['frame']!=110]
                self.assert_failed(e.run(),'prior_execution_prefix_hull')

    def test_prefix_unavailable_advisory_is_false_diagnostic_and_does_not_veto_other_motion(self):
        e=self.evidence;e.execution_prefix();p=e.chosen['brake']['execution_prefix']
        p.update(model=None,ok=False,road=dict(ok=False,reason='execution_prefix_unavailable',detail='fixture unavailable'),
            contact=dict(ok=False,reason='prefix_contact_unavailable'),roi_support=dict(ok=False,reason='execution_prefix_model_unavailable'))
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        summary=result['progressive']['execution_prefix_summary']
        self.assertEqual(summary['backup_false'],1);self.assertEqual(summary['unavailable'],1)

    def test_legacy_has_no_recorded_causal_prefix_summary(self):
        result=self.evidence.run();p=result['progressive']
        self.assertTrue(all(result['checks'].values()),p['errors'])
        self.assertFalse(p['execution_prefix_required']);self.assertIsNone(p['execution_prefix_summary'])
        self.assertFalse(p['prior_execution_prefix_hull']['required'])

    def test_preview_continuation_rebuilds_81_nodes_without_replacing_actual_first_41(self):
        e=self.evidence;row=e.control_preview();result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        summary=result['progressive']['control_preview_summary']
        self.assertEqual(summary['preview_true_selected'],1)
        self.assertTrue(summary['ranking_only']);self.assertFalse(summary['preview_contact_evaluated'])
        preview=row['candidates'][0]['control_preview'];base=row['candidates'][0]['execution_prefix']
        self.assertEqual(len(preview['model']['branches'][0]['times_s']),81)
        self.assertEqual(len(base['model']['branches'][0]['times_s']),41)
        self.assertEqual(preview['model']['extended_first_41_branches_sha256'],audit._prefix_json_hash(base['model']['branches']))

    def test_preview_original_cost_prefers_first_clear_after_a_rejected_preview(self):
        e=self.evidence;row=e.control_preview(('outside','clear'));result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        self.assertEqual(row['control_preview_selection']['selected_index'],1)
        self.assertEqual(result['progressive']['control_preview_summary']['road_fail_attempts'],1)
        self.assertEqual(row['candidates'][0]['gate'],'certified')

    def test_preview_pool_and_unavailable_fallback_retain_the_first_hard_safe_motion(self):
        for mode,reason in (('outside','pool_exhausted_first_core_fallback'),('unavailable','unavailable_first_core_fallback')):
            with tempfile.TemporaryDirectory() as folder:
                e=Evidence(folder);row=e.control_preview((mode,));result=e.run()
                self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
                self.assertEqual(row['gate'],'selected');self.assertEqual(row['control_preview_selection']['reason'],reason)
                self.assertEqual(result['progressive']['control_preview_summary']['fallback_selected'],1)

    def test_preview_19_attempt_budget_does_not_count_30_prior_hard_rejections(self):
        e=self.evidence;row=e.control_preview(('outside',)*19,hard_rejections=30);result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        selection=row['control_preview_selection']
        self.assertEqual(selection['preview_attempts'],19);self.assertEqual(selection['core_evaluated_count'],49)
        self.assertEqual(selection['selected_index'],30)
        self.assertEqual(selection['reason'],'budget_exhausted_first_core_fallback')
        selection['maximum_attempts']=20
        self.assert_failed(e.run(),'control_preview_ranking_rebuilt')

    def test_preview_no_hard_safe_candidate_records_no_preview_attempt(self):
        e=self.evidence;row=e.control_preview((),hard_rejections=2);result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        self.assertEqual(row['gate'],'field_emergency')
        self.assertEqual(result['progressive']['control_preview_summary']['no_core_safe_frames'],1)
        self.assertEqual(result['progressive']['control_preview_summary']['attempts'],0)

    def test_preview_continuation_future_pose_B_and_decay_clock_tamper_are_rejected(self):
        for mode in ('future','first41','buffer','decay'):
            with tempfile.TemporaryDirectory() as folder:
                e=Evidence(folder);row=e.control_preview();model=row['candidates'][0]['control_preview']['model']
                if mode=='future':model['branches'][0]['local_poses'][65][0]+=.001
                elif mode=='first41':model['branches'][0]['local_poses'][20][0]+=.001
                elif mode=='buffer':model['residual_envelope']['maximum_offset_m']=.081
                else:model['residual_decay_clock_s']=.4
                self.assert_failed(e.run(),'control_preview_ranking_rebuilt')

    def test_preview_exact_base_control_hash_and_full_road_queries_are_rebuilt(self):
        for mode in ('source','hash','counter'):
            with tempfile.TemporaryDirectory() as folder:
                e=Evidence(folder);row=e.control_preview();p=row['candidates'][0]['control_preview']
                if mode=='source':p['source']['base_control_sha256']='0'*64
                elif mode=='hash':p['road']['body_checks'][60]['query_points_sha256']='0'*64
                else:p['road']['body_checks'][60]['query_requests']-=1
                self.assert_failed(e.run(),'control_preview_ranking_rebuilt')

    def test_preview_cannot_skip_better_original_cost_or_change_its_cost_formula(self):
        for mode in ('skip','cost'):
            with tempfile.TemporaryDirectory() as folder:
                e=Evidence(folder);row=e.control_preview()
                if mode=='cost':row['candidates'][0]['cost']+=.001
                else:
                    item=copy.deepcopy(row['candidates'][0]);item.pop('control_preview');item.update(gate='ranked',cost=-1.,progress_m=1./1.5)
                    row['candidates'].append(item)
                self.assert_failed(e.run(),'control_preview_ranking_rebuilt')

    def test_preview_first_true_cannot_be_passed_over_for_another_true_candidate(self):
        e=self.evidence;row=e.control_preview();first=row['candidates'][0]
        second=copy.deepcopy(first);second.update(cost=1.,progress_m=-1./1.5)
        first['gate']='certified';row['candidates'].append(second);row['selected_candidate_index']=1
        s=row['control_preview_selection'];s.update(attempted_indices=[0,1],selected_index=1,core_evaluated_count=2,core_safe_count=2,preview_attempts=2)
        self.assert_failed(e.run(),'control_preview_ranking_rebuilt')

    def test_preview_fallback_cannot_switch_to_the_second_hard_safe_candidate(self):
        e=self.evidence;row=e.control_preview(('outside','outside'))
        row['candidates'][0]['gate']='certified';row['candidates'][1]['gate']='accepted'
        row['selected_candidate_index']=1;row['control_preview_selection']['selected_index']=1
        self.assert_failed(e.run(),'control_preview_ranking_rebuilt')

    def test_p18_actual_prefix_remains_compatible_without_preview_source_or_summary(self):
        e=self.evidence;e.execution_prefix();result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        self.assertFalse(result['progressive']['control_preview_required'])
        self.assertIsNone(result['progressive']['control_preview_summary'])

    def test_native_v2_small_brake_is_normalized_before_planning_and_actual_binding(self):
        e=self.evidence;proof=e.small_brake();result=e.run()
        self.assertGreater(proof['raw_control']['brake'],0.)
        self.assertEqual(proof['normalized_control']['brake'],0.)
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        summary=result['progressive']['normalized_command_summary']
        self.assertTrue(summary['source_pinned']);self.assertEqual(summary['selected_rebuilt'],1)
        self.assertEqual(summary['raw_to_final_changed_records'],1);self.assertEqual(summary['brake_deadband_records'],1)

    def test_native_v1_archive_is_not_retroactively_normalized_to_hide_its_mismatch(self):
        e=self.evidence;e.legacy_unbound_small_brake();result=e.run()
        self.assertFalse(result['progressive']['native_command_postprocess_required'])
        self.assertIsNone(result['progressive']['normalized_command_summary'])
        self.assert_failed(result,'execution_control_rebuilt')

    def test_native_normalization_strict_boundaries_and_state_order_are_independent(self):
        e=self.evidence;e.geometric()
        contexts=[dict(decision_active=active,control_mode=mode,physical_execution=physical)
            for active,mode,physical in ((False,'off',False),(True,'recommended_trajectory',True),
                (True,'hold',True),(True,'emergency_brake',False),(True,'recovery',False),(True,'recovery',True))]
        for context in contexts:
            for brake in (0.,.049999999,.05,.1,.100000001,1.):
                raw=dict(steer=.123,throttle=.4,brake=brake)
                proof=e.execution.normalize_control(raw,context)['proof']
                final,_=audit._rebuild_normalized_command(proof,context)
                again,_=audit._native_normalized_command(final,context)
                self.assertEqual(final,again)
        c=dict(decision_active=True,control_mode='recommended_trajectory',physical_execution=True)
        self.assertEqual(audit._native_normalized_command(dict(steer=0.,throttle=.4,brake=.05),c)[0]['brake'],.05)
        self.assertEqual(audit._native_normalized_command(dict(steer=0.,throttle=.4,brake=.1),c)[0]['throttle'],.4)

    def test_native_normalization_binds_actual_decision_property_not_route_physical_flag(self):
        e=self.evidence;row,item,nav,control,speed=e.nominal_handoff()
        context=dict(decision_active=True,control_mode='recovery',physical_execution=False)
        raw=dict(steer=nav['nominal_steer'],throttle=.4,brake=.2)
        norm=e.execution.normalize_control(raw,context);final={k:norm[k] for k in ('steer','throttle','brake')}
        nav.update(native_command_postprocess=norm['proof'],original_throttle=.4,original_brake=.2,
            throttle=final['throttle'],brake=final['brake'],longitudinal_unchanged=False)
        control['returned_controls'][0].update(final);speed['returned_control']=dict(final)
        speed['decision'].update(control_mode='recovery',physical_execution=False)
        speed.update(trust_risk_enabled=True,trust_risk_control_mode='recovery',physical_execution=True)
        result=e.run();self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        nav['native_command_postprocess']['context']['physical_execution']=True
        self.assert_failed(e.run(),'native_command_postprocess_rebuilt')

    def test_native_normalization_missing_or_stale_context_cannot_be_replaced_by_interface_flags(self):
        for mode in ('missing_property','stale','mode'):
            with tempfile.TemporaryDirectory() as folder:
                e=Evidence(folder);e.geometric();s=e.speed[0]
                if mode=='missing_property':s['decision'].pop('physical_execution')
                elif mode=='stale':s['decision']['step']+=1
                else:s['trust_risk_control_mode']='hold'
                self.assert_failed(e.run(),'native_command_postprocess_rebuilt')

    def test_native_normalization_pinned_source_snapshot_and_metadata_are_mandatory(self):
        for mode in ('source','receipt','metadata','observer'):
            with tempfile.TemporaryDirectory() as folder:
                e=Evidence(folder);e.geometric()
                if mode=='source':
                    path=e.folder/'actual_command_postprocess_source.py';path.write_text(path.read_text().replace('if brake < 0.05:','if brake <= 0.05:'))
                    e.identity['sha256'][path.name]=audit._digest(path)
                elif mode=='receipt':e.identity['native_command_postprocess']['strict']=False
                elif mode=='metadata':
                    path=e.folder/'policy_manifest.json';m=json.loads(path.read_text());m['native_command_postprocess']['brake_deadband']=.06
                    path.write_text(json.dumps(m));e.identity['sha256'][path.name]=audit._digest(path)
                else:
                    path=e.folder/'speed_probe.py';path.write_text(path.read_text().replace("getattr(result,'physical_execution',False)",'True'))
                    e.identity['sha256'][path.name]=audit._digest(path)
                self.assert_failed(e.run(),'native_command_postprocess_rebuilt')

    def test_native_raw_final_flags_scope_and_actual_application_are_rebuilt(self):
        for mode in ('raw','flag','idempotent','scope','actual'):
            with tempfile.TemporaryDirectory() as folder:
                e=Evidence(folder);p=e.small_brake()
                if mode=='raw':p['raw_control']['brake']+=.001
                elif mode=='flag':p['brake_deadband_applied']=False
                elif mode=='idempotent':p['idempotent']=False
                elif mode=='scope':p['scope']='unverified'
                else:e.controls[-1]['returned_controls'][0]['brake']=p['raw_control']['brake']
                self.assert_failed(e.run(),'native_command_postprocess_rebuilt')

    def test_bound_map_cache_context_cannot_reuse_another_actor_frame_or_clock(self):
        for mode in ('actor','frame','time','pose','source','missing'):
            with tempfile.TemporaryDirectory() as folder:
                e=Evidence(folder);p=e.execution_prefix();resolver=p['road']['resolver'];c=resolver['cache_context']
                if mode=='actor':c['actor_id']+=1
                elif mode=='frame':c['world_frame']+=1
                elif mode=='time':c['planner_timestamp']+=.05
                elif mode=='pose':c['pose_matches']=False
                elif mode=='source':c['source']='unknown_map'
                else:resolver.pop('cache_context')
                self.assert_failed(e.run(),'execution_prefix_rebuilt')

    def test_preview_road_cache_context_stays_bound_to_its_actual_prefix(self):
        e=self.evidence;row=e.control_preview();record=row['candidates'][0]
        record['control_preview']['road']['resolver']['cache_context']['world_id']+=1
        self.assert_failed(e.run(),'control_preview_ranking_rebuilt')

    def test_continuous_certificate_accepts_truthful_native_rejection_without_old_thresholds(self):
        result=self.evidence.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertEqual(result['progressive']['selected_native_admissible_false'],1)
        self.assertFalse(self.evidence.chosen['native_admissible'])
        self.assertEqual(self.evidence.chosen['peak'],.99)
        self.assertFalse(result['progressive']['driving_surface_required'])
        self.assertIsNone(result['progressive']['driving_surface_summary'])

    def test_self_reported_contact_ok_does_not_hide_a_new_collision(self):
        e=self.evidence
        for track in e.tracks:track['xy']=[[0.,1.]]*11
        e.predictions[0]['predictions'][0]['positions']=[[0.,1.]]*10
        result=e.run()
        self.assertTrue(result['checks']['exact_fused_forecasts'])
        self.assert_failed(result,'continuous_contact_rebuilt')

    def test_brake_fast_bound_and_unsupported_geometry_are_independently_rebuilt(self):
        e=self.evidence
        e.chosen['brake']['execution_bounds'][1][4]=[5.,3.]
        self.assert_failed(e.run(),'brake_contact_rebuilt')
        e.chosen['brake']['execution_bounds'][1][4]=[0.,.15]
        e.chosen['geometry']=[[1.,i*.2] for i in range(1,61)]
        self.assert_failed(e.run(),'continuous_contact_rebuilt')

    def test_scalar_ok_is_not_enough_and_recorded_proof_tampering_fails(self):
        e=self.evidence
        e.chosen['contact']['intervals_checked']+=1
        self.assert_failed(e.run(),'continuous_contact_rebuilt')

    def test_controller_speed_level_and_actual_navigation_application_must_match(self):
        e=self.evidence
        e.speed[0]['command_speed_mps']=2.
        self.assert_failed(e.run(),'controls')
        e.speed[0]['command_speed_mps']=1.
        e.speed[0]['decision']['level']=3
        self.assert_failed(e.run(),'controls')
        e.speed[0]['decision']['level']=2
        e.controls[0]['returned_controls'][0]['steer']=.2
        self.assert_failed(e.run(),'controls')

    def test_delivered_rsu_clock_and_original_fused_prediction_cannot_be_relabelled(self):
        e=self.evidence
        e.frames[0]['stamps']['rsu']=.7
        self.assert_failed(e.run(),'rsu_clock')
        e.frames[0]['stamps']['rsu']=.6
        e.tracks[0]['xy'][4]=[5.,4.]
        self.assert_failed(e.run(),'exact_fused_forecasts')

    def test_staged_source_and_actual_model_file_tampering_are_rejected(self):
        e=self.evidence
        (e.folder/'l2_field/contact.py').write_text('# forged always-clear contact\n')
        self.assert_failed(e.run(),'staged_identity')
        self.assert_failed(e.run(),'continuous_contact_rebuilt')
        Path(e.models[0]['path']).write_bytes(b'changed')
        self.assert_failed(e.run(),'loads_observed')

    def test_first_l0_cannot_masquerade_as_existing_field_ownership(self):
        e=self.evidence
        e.frames[0].update(original_level=0,active_owned=True)
        self.assert_failed(e.run(),'gate')

    def test_owned_l3_can_continue_but_new_nominal_handoff_requires_its_own_proofs(self):
        e=self.evidence
        row,control,speed,nav=e.append(original=3)
        self.assertTrue(all(e.run()['checks'].values()))
        row.update(gate='handoff',original_level=0,level=0,final='keep+cruise')
        item=copy.deepcopy(row['candidates'][0]);item['path']='keep+cruise'
        row['handoff']=dict(candidate=item,alignment=dict(ok=True),
                            actual_selected_execution_bounds=copy.deepcopy(item['execution_bounds']))
        speed['decision']['level']=0;nav['authority']='NAV_PP_V1'
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertEqual(result['progressive']['handoffs'],1)
        row['handoff']['candidate']['brake']['execution_bounds'][1][5]=[5.,3.]
        self.assert_failed(e.run(),'brake_contact_rebuilt')

    def test_nominal_controller_path_road_is_a_hard_moving_requirement(self):
        e=self.evidence
        e.chosen['nominal_road']['ok']=False
        self.assert_failed(e.run(),'selected_road_checks')

    def test_advisory_native_backup_collision_is_truthful_and_not_a_moving_veto(self):
        e=self.evidence
        e.chosen['backup_advisory']=True
        brake=e.chosen['brake']
        brake['xy']=[[.5*i,.3*i] for i in range(1,11)]
        brake['geometry']=copy.deepcopy(brake['xy'])
        brake['execution_bounds']=[copy.deepcopy(brake['xy']),copy.deepcopy(brake['xy'])]
        brake['contact']=e.loader(e.Field(e.tracks,.2),audit._candidate(brake),.2,[.5,.2])
        self.assertFalse(brake['contact']['ok'])
        brake['kinematic_proof']['ok']=False
        brake['kinematic_proof'].update(contract='native_braking_rollout_v1',diagnostic_only=True,
            source='manager._emergency_stop_candidate',steering_source='manager._nominal_steer')
        brake.update(path='keep+emergency_stop',speed=0.)
        brake['road']['ok']=False;brake['nominal_road']['ok']=False
        brake['execution_bounds_road'][1]['ok']=False
        brake['backup_control']=dict(steer=.05,brake=1.,throttle=0.)
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertEqual(result['progressive']['advisory_backup_contact_false'],1)
        self.assertFalse(brake['contact']['ok'])
        brake['contact']['ok']=True
        self.assert_failed(e.run(),'brake_contact_rebuilt')

    def test_advisory_backup_cannot_relax_moving_contact_dynamics_or_steering_log(self):
        e=self.evidence
        e.chosen['backup_advisory']=True
        brake=e.chosen['brake']
        brake['kinematic_proof'].update(contract='native_braking_rollout_v1',diagnostic_only=True,
            source='manager._emergency_stop_candidate',steering_source='manager._nominal_steer')
        brake.update(path='keep+emergency_stop',speed=0.)
        brake['backup_control']=dict(steer=.5,brake=1.,throttle=0.)
        self.assert_failed(e.run(),'backup_control_record')
        brake['backup_control']['steer']=.05
        e.chosen['kinematic_proof']['ok']=False
        self.assert_failed(e.run(),'progressive_kinematics')
        e.chosen['kinematic_proof']['ok']=True
        for track in e.tracks:track['xy']=[[0.,1.]]*11
        e.predictions[0]['predictions'][0]['positions']=[[0.,1.]]*10
        self.assert_failed(e.run(),'continuous_contact_rebuilt')

    def test_first_l2_without_a_solution_must_really_apply_emergency_braking(self):
        e=self.evidence
        row=e.frames[0]
        row.update(field_built=False,gate='field_emergency',level=3,speed=0.,
                   xy=copy.deepcopy(e.chosen['brake']['xy']))
        speed=e.speed[0];speed.update(command_speed_mps=0.,
                                    input_waypoints=[[x,-y] for x,y in row['xy']])
        speed['decision']['level']=3
        e.controls[0]['returned_controls'][0].update(throttle=0.,brake=1.,steer=.05)
        e.navigation[0].update(throttle=0.,brake=1.,applied_steer=.05,authority='NOMINAL_BRAKE')
        self.assertTrue(all(e.run()['checks'].values()))
        e.controls[0]['returned_controls'][0]['steer']=.2
        e.navigation[0]['applied_steer']=.2
        result=e.run()
        self.assertTrue(result['checks']['controls'])
        self.assert_failed(result,'field_emergency_brake')
        row.update(gate='inactive',level=2,trigger_level=2)
        self.assert_failed(e.run(),'gate')

    def test_advisory_backup_source_cannot_be_a_different_selected_path_stop(self):
        e=self.evidence
        e.chosen['backup_advisory']=True
        brake=e.chosen['brake']
        brake['kinematic_proof'].update(contract='native_braking_rollout_v1',diagnostic_only=True,
            source='manager._emergency_stop_candidate',steering_source='manager._nominal_steer')
        brake.update(path='keep+emergency_stop',speed=0.)
        brake['backup_control']=dict(steer=.05,brake=1.,throttle=0.)
        self.assertTrue(all(e.run()['checks'].values()))
        brake['kinematic_proof']['source']='stop_on_new_lateral_path'
        self.assert_failed(e.run(),'backup_control_record')

    def test_handoff_must_use_actual_keep_cruise_name_and_both_execution_bounds(self):
        e=self.evidence
        row,control,speed,nav=e.append(gate='handoff',original=0)
        row.update(level=0,final='keep+cruise')
        item=copy.deepcopy(row['candidates'][0]);item['path']='keep+cruise'
        row['handoff']=dict(candidate=item,alignment=dict(ok=True),
                            actual_selected_execution_bounds=copy.deepcopy(item['execution_bounds']))
        speed['decision']['level']=0;nav['authority']='NAV_PP_V1'
        self.assertTrue(all(e.run()['checks'].values()))
        row['handoff']['actual_selected_execution_bounds'][1][4][1]+=.1
        self.assert_failed(e.run(),'handoff_control_chain')
        row['handoff']['actual_selected_execution_bounds']=copy.deepcopy(item['execution_bounds'])
        row['final']=item['path']='field_fake_nominal'
        self.assert_failed(e.run(),'handoff_control_chain')

    def test_invalid_input_can_apply_real_l3_without_fabricating_a_clear_contact_proof(self):
        e=self.evidence
        row,control,speed,nav=e.append(gate='field_emergency',original=3)
        row.update(field_built=False,level=3,speed=0.,xy=copy.deepcopy(e.chosen['brake']['xy']))
        speed.update(command_speed_mps=0.,input_waypoints=[[x,-y] for x,y in row['xy']])
        speed['decision']['level']=3
        control['returned_controls'][0].update(brake=1.,throttle=0.,steer=.05)
        nav.update(brake=1.,throttle=0.,applied_steer=.05,authority='NOMINAL_BRAKE')
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertEqual(result['progressive']['selected'],1)
        control['returned_controls'][0]['throttle']=.1
        self.assert_failed(e.run(),'field_emergency_brake')

    def test_duplicate_steps_missing_bounds_and_unknown_output_gate_fail_closed(self):
        e=self.evidence
        e.frames.append(copy.deepcopy(e.frames[0]))
        self.assert_failed(e.run(),'progressive_records_valid')
        e.frames.pop()
        del e.chosen['execution_bounds']
        self.assert_failed(e.run(),'continuous_contact_rebuilt')
        e.frames[0]['gate']='arbitrary_unchecked_motion'
        self.assert_failed(e.run(),'gate')

    def test_road_and_new_physical_feasibility_remain_required(self):
        e=self.evidence
        e.chosen['brake']['execution_bounds_road'][1]['ok']=False
        self.assert_failed(e.run(),'selected_road_checks')
        e.chosen['brake']['kinematic_proof']['maximum_stop_time_s']=2.2
        self.assert_failed(e.run(),'progressive_kinematics')

    def test_held_actual_control_cannot_silently_change_between_decisions(self):
        e=self.evidence
        held=copy.deepcopy(e.controls[0]);held.update(step=9,frame=109,provider='HELD_PREVIOUS',computed_provider='HELD_PREVIOUS')
        e.controls.append(held)
        self.assertTrue(e.run()['checks']['controls'])
        held['returned_controls'][0]['brake']=1.
        self.assert_failed(e.run(),'controls')

    def test_executed_backup_is_bound_to_previous_actual_held_control_not_nominal_route(self):
        e=self.evidence
        e.executed()
        e.navigation[0]['nominal_steer']=.8
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        e.controls[0]['returned_controls'][0]['steer']=.8
        self.assert_failed(e.run(),'backup_control_record')

    def test_executed_backup_curvature_and_prior_control_provenance_are_checked(self):
        e=self.evidence;brake=e.executed()
        brake['kinematic_proof']['curvature']+=.1
        self.assert_failed(e.run(),'backup_control_record')
        brake['kinematic_proof']['curvature']=brake['kinematic_proof']['steering_mapping']['curvature_inv_m']
        e.controls[0]['frame']=106
        self.assert_failed(e.run(),'backup_control_record')

    def test_tracking_tube_cannot_shrink_actual_body_or_disagree_with_effective_footprint(self):
        e=self.evidence;e.executed()
        e.frames[0]['tracking']['bound_m']=.04
        self.assert_failed(e.run(),'tracking_envelope')
        e.frames[0]['tracking']['bound_m']=.05
        e.frames[0]['physical_ego_extent']=[.4,.2]
        e.frames[0]['ego_extent']=[.45,.25]
        self.assert_failed(e.run(),'tracking_envelope')
        e.frames[0]['physical_ego_extent']=[.5,.2]
        self.assert_failed(e.run(),'tracking_envelope')

    def test_executed_emergency_rebuilds_false_contact_and_uses_that_same_brake_steer(self):
        e=self.evidence;brake=e.executed();row=e.frames[0]
        for track in e.tracks:track['xy']=[[0.,.1]]*11
        e.predictions[0]['predictions'][0]['positions']=[[0.,.1]]*10
        brake['contact']=e.loader(e.Field(e.tracks,.2),audit._candidate(brake),.2,row['ego_extent'])
        self.assertFalse(brake['contact']['ok'])
        row.update(gate='field_emergency',level=3,speed=0.,final='keep+emergency_stop',
                   emergency_candidate=brake,xy=copy.deepcopy(brake['xy']),candidates=[])
        e.speed[0].update(command_speed_mps=0.,input_waypoints=[[x,-y] for x,y in row['xy']])
        e.speed[0]['decision']['level']=3
        e.controls[1]['returned_controls'][0].update(steer=-.02,brake=1.,throttle=0.)
        e.navigation[0].update(applied_steer=-.02,brake=1.,throttle=0.,nominal_steer=.8)
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertEqual(result['progressive']['emergency_contact_false'],1)
        brake['contact']['ok']=True
        self.assert_failed(e.run(),'emergency_contact_rebuilt')
        brake['contact']['ok']=False
        e.controls[1]['returned_controls'][0]['steer']=.8;e.navigation[0]['applied_steer']=.8
        self.assert_failed(e.run(),'field_emergency_brake')

    def test_proof_clock_must_match_actual_predictor_and_planner_clocks(self):
        e=self.evidence;e.executed()
        e.predictions[0]['context']['future_dt']=.1
        self.assert_failed(e.run(),'forecast_clock')

    def test_executed_mode_cannot_silently_use_legacy_emergency_without_its_certificate(self):
        e=self.evidence;brake=e.executed();row=e.frames[0]
        row.update(gate='field_emergency',level=3,speed=0.,final='keep+emergency_stop',
                   xy=copy.deepcopy(brake['xy']),candidates=[])
        e.speed[0].update(command_speed_mps=0.,input_waypoints=[[x,-y] for x,y in row['xy']])
        e.speed[0]['decision']['level']=3
        e.controls[1]['returned_controls'][0].update(steer=.05,brake=1.,throttle=0.)
        e.navigation[0].update(applied_steer=.05,brake=1.,throttle=0.)
        self.assertTrue(e.run()['checks']['controls'])
        self.assert_failed(e.run(),'field_emergency_brake')

    def test_tracking_samples_hull_corner_residual_and_history_bound_are_independently_replayed(self):
        e=self.evidence;e.executed()
        row,control,speed,nav=e.append(gate='inactive',original=0)
        row.update(field_built=False,level=0,trigger_level=0,active_owned=False)
        speed['decision']['level']=0;nav['authority']='NAV_PP_V1'
        e.refresh_tracking()
        self.assertEqual(len(row['tracking']['samples']),1)
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertTrue(result['progressive']['tracking_samples_independently_rebuilt'])
        row['tracking']['samples'][0]['predicted_tube_hull_local'][0][0]+=.1
        self.assert_failed(e.run(),'tracking_samples_rebuilt')
        e.refresh_tracking()
        row['tracking']['samples']=[]
        self.assert_failed(e.run(),'tracking_samples_rebuilt')

    def test_tracking_pose_must_match_same_frame_scene_not_an_invented_straight_motion(self):
        e=self.evidence;e.executed()
        e.predictions[0]['context']['ego_pose']['x']=.4
        self.assert_failed(e.run(),'tracking_samples_rebuilt')

    def test_only_the_first_tracking_frame_can_be_exempt_from_scene_coobservation(self):
        e=self.evidence;e.executed()
        e.scene=[]
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertEqual(result['progressive']['tracking_replay']['unobserved_bootstrap_steps'],[8])

    def test_signed_negative_stop_jitter_uses_actual_nav_max_zero_speed_mapping(self):
        e=self.evidence;brake=e.executed()
        raw=-.00018349821973053572
        e.speed[0]['ego_speed']=raw
        mapping=brake['kinematic_proof']['steering_mapping']
        mapping.update(raw_ego_speed_mps=raw,speed_mapping='max(0, raw_ego_speed_mps)',
                       ego_speed_mps=0.,curve_query_kmh=0.,steering_scale=1.)
        curvature=__import__('math').tan(-.02*.65)/2.7
        mapping['curvature_inv_m']=curvature;brake['kinematic_proof']['curvature']=curvature
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertEqual(e.speed[0]['ego_speed'],raw)
        mapping['raw_ego_speed_mps']=0.
        self.assert_failed(e.run(),'backup_control_record')

    def test_nonfinite_signed_speed_is_not_hidden_by_clamping(self):
        e=self.evidence;brake=e.executed()
        mapping=brake['kinematic_proof']['steering_mapping']
        mapping.update(raw_ego_speed_mps=float('nan'),speed_mapping='max(0, raw_ego_speed_mps)')
        self.assert_failed(e.run(),'backup_control_record')

    def test_geometric_controller_is_rebuilt_and_bound_to_actual_application(self):
        e=self.evidence;e.geometric()
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertEqual(result['progressive']['execution_controller'],audit.EXECUTION_CONTROLLER)
        self.assertEqual(len(result['progressive']['execution_control_rebuilt']),1)
        e.navigation[0]['progressive_control']['result']['proof']['geometry_sha256']='forged'
        self.assert_failed(e.run(),'execution_control_rebuilt')

    def test_self_consistent_geometric_request_cannot_change_certified_geometry(self):
        e=self.evidence;request=e.geometric()
        request['geometry'][12][0]=.04
        e.recompute_geometric()
        self.assertTrue(e.run()['checks']['controls'])
        self.assert_failed(e.run(),'execution_control_rebuilt')

    def test_self_consistent_geometric_request_cannot_change_current_step_or_speed(self):
        for mutation in ('step','ego_speed_mps','target_speed_mps'):
            with self.subTest(mutation=mutation):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);request=e.geometric()
                if mutation=='step':request.update(step=12,selected_step=12)
                else:request[mutation]=2.
                e.recompute_geometric()
                self.assert_failed(e.run(),'execution_control_rebuilt')

    def test_geometric_request_physics_must_match_installed_identity_and_current_rollout(self):
        e=self.evidence;request=e.geometric()
        request['physics']['wheelbase_m']=3.
        e.recompute_geometric()
        self.assert_failed(e.run(),'execution_control_rebuilt')
        e.navigation[0]['own_physics']['wheelbase_m']=3.
        e.navigation_identity['physics'][0]=3.
        (e.folder/'M2_C1_navigation_control.identity.json').write_text(json.dumps(e.navigation_identity))
        self.assert_failed(e.run(),'execution_control_rebuilt')

    def test_geometric_controller_source_and_longitudinal_authority_are_required(self):
        e=self.evidence;e.geometric()
        e.navigation[0]['longitudinal_unchanged']=True
        self.assert_failed(e.run(),'controls')
        self.assert_failed(e.run(),'execution_control_rebuilt')
        e.navigation[0]['longitudinal_unchanged']=False
        (e.folder/'l2_field/execution_control.py').write_text('# forged execution controller\n')
        self.assert_failed(e.run(),'staged_identity')
        self.assert_failed(e.run(),'execution_control_rebuilt')

    def test_geometric_control_cannot_skip_speed_probe_or_apply_reverse(self):
        e=self.evidence;e.geometric()
        e.speed[0]['returned_control']['throttle']=.3
        self.assert_failed(e.run(),'execution_control_rebuilt')
        e.recompute_geometric()
        e.controls[-1]['returned_controls'][0]['reverse']=True
        self.assert_failed(e.run(),'execution_control_rebuilt')

    def test_new_control_marker_cannot_be_used_in_legacy_policy(self):
        e=self.evidence;e.geometric()
        e.identity.pop('execution_controller')
        self.assert_failed(e.run(),'controls')

    def test_new_control_request_cannot_change_frozen_limits_or_lookahead(self):
        e=self.evidence;request=e.geometric()
        request['limits']['max_throttle']=e.execution.DEFAULT_LIMITS['max_throttle']+.01
        self.assert_failed(e.run(),'execution_control_rebuilt')
        request['limits']=copy.deepcopy(e.execution.DEFAULT_LIMITS)
        request['lookahead_seconds']=1.
        self.assert_failed(e.run(),'execution_control_rebuilt')

    def test_immediate_brake_formula_native_geometry_nominal_and_fast_are_rebuilt(self):
        e=self.evidence;e.immediate()
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertEqual(len(result['progressive']['immediate_brake_bounds']),1)
        self.assertTrue(result['progressive']['immediate_brake_bounds'][0]['native_geometry_nominal_fast_rebuilt'])

    def test_immediate_brake_metadata_tampering_is_not_hidden_by_contact_success(self):
        for key,value in (('deceleration_mps2',12.),('latency_s',.2),('target_speed_mps',.3),
                          ('ego_speed_mps',2.),('nominal_unchanged',False),('native_metrics_recomputed',True)):
            with self.subTest(key=key):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);brake=e.immediate()
                brake['kinematic_proof']['slow_execution_override'][key]=value
                result=e.run()
                self.assertTrue(result['checks']['brake_contact_rebuilt'])
                self.assert_failed(result,'immediate_brake_bound_rebuilt')

    def test_original_slow_provenance_cannot_be_invented(self):
        e=self.evidence;brake=e.immediate()
        brake['kinematic_proof']['slow_execution_override']['native_slow_xy'][0][1]+=.1
        self.assert_failed(e.run(),'immediate_brake_bound_rebuilt')

    def test_changing_native_nominal_fast_or_geometry_fails_even_after_recertification(self):
        for target in ('xy','fast','geometry','slow'):
            with self.subTest(target=target):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);brake=e.immediate()
                if target=='xy':brake['xy'][4][1]+=.01
                elif target=='fast':brake['execution_bounds'][1][4][1]+=.01
                elif target=='slow':brake['execution_bounds'][0][4][1]+=.01
                else:brake['geometry'][-1][1]+=.01
                e.refresh_tracking()
                result=e.run()
                self.assertTrue(result['checks']['brake_contact_rebuilt'])
                self.assert_failed(result,'immediate_brake_bound_rebuilt')

    def test_immediate_brake_requires_fixed_actual_config_and_preserved_diagnostic(self):
        e=self.evidence;brake=e.immediate()
        e.identity['sha256'].pop('agent.yaml')
        self.assert_failed(e.run(),'immediate_brake_bound_rebuilt')
        e.identity['sha256']['agent.yaml']=audit._digest(e.folder/'agent.yaml')
        brake['kinematic_proof']['native_method']='invented_stop'
        self.assert_failed(e.run(),'immediate_brake_bound_rebuilt')

    def test_prior_execution_tube_checks_actual_body_at_every_held_tick(self):
        e=self.evidence;e.geometric();e.actual_ticks()
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        record=result['progressive']['prior_execution_tube']
        self.assertTrue(record['required'])
        self.assertEqual(record['checked_ticks'],4)
        self.assertEqual(record['violations'],[])
        self.assertEqual(record['intervals'][0]['bound_at_decision_m'],.08)

    def test_mid_interval_body_departure_fails_even_when_decision_poses_are_aligned(self):
        e=self.evidence;e.geometric();e.actual_ticks()
        # Leave the previously certified tube only between planning instants.
        e.scene[2]['ego']['y']=.3
        e.scene[2]['ego']['transform']['y']=.3
        result=e.run()
        self.assertTrue(result['checks']['tracking_samples_rebuilt'])
        self.assert_failed(result,'prior_execution_tube')
        record=result['progressive']['prior_execution_tube']
        self.assertEqual(record['checked_ticks'],4)
        self.assertEqual(record['violations'][0]['actual_frame'],110)
        self.assertAlmostEqual(record['violations'][0]['outside_m'],.22,places=9)

    def test_prior_execution_tube_rejects_missing_tick_or_changed_sampling_clock(self):
        e=self.evidence;e.geometric();e.actual_ticks()
        original=copy.deepcopy(e.scene)
        e.scene=[r for r in e.scene if r['frame']!=110]
        self.assert_failed(e.run(),'prior_execution_tube')
        e.scene=original;e.scene[2]['t']+=.01
        self.assert_failed(e.run(),'prior_execution_tube')

    def test_a_later_larger_tracking_bound_does_not_retroactively_approve_execution(self):
        e=self.evidence;e.geometric()
        row,control,speed,nav=e.append(original=2)
        e.predictions[-1]['context']['ego_pose']=dict(x=.2,y=.3,yaw=0.)
        e.scene[-1]['ego'].update(x=.2,y=.3,yaw=0.,transform=dict(x=.2,y=.3,yaw=0.))
        for index in range(1,4):
            pose=dict(x=.05*index,y=.075*index,yaw=0.)
            e.scene.append(dict(frame=108+index,t=1.+.05*index,
                ego=dict(pose,ex=.5,ey=.2,speed=1.,transform=pose.copy())))
            held=copy.deepcopy(e.controls[1]);held.update(step=8+index,frame=108+index,
                provider='HELD_PREVIOUS',computed_provider='HELD_PREVIOUS')
            e.controls.append(held)
        e.controls.sort(key=lambda r:r['step'])
        request=nav['progressive_control']['request'];request.update(step=12,selected_step=12)
        computed=e.execution.compute_control(request)
        nav['progressive_control']['result']=computed
        nav.update(applied_steer=computed['steer'],throttle=computed['throttle'],brake=computed['brake'])
        values={key:computed[key] for key in ('steer','throttle','brake')}
        control['returned_controls'][0].update(values);speed['returned_control']=values.copy()
        # The immediately preceding actual steer is now the first new
        # geometric controller's zero steer, rather than fixture's old -.02.
        brake=row['candidates'][0]['brake'];brake['backup_control']['steer']=0.
        origin=brake['kinematic_proof'];origin.update(prior_applied_steer=0.,curvature=0.)
        origin['steering_mapping'].update(normalized_steer=0.,curvature_inv_m=0.)
        e.refresh_tracking()
        self.assertGreater(row['tracking']['bound_m'],.25)
        result=e.run()
        self.assertTrue(result['checks']['tracking_samples_rebuilt'],result['progressive']['errors'])
        self.assertTrue(result['checks']['execution_control_rebuilt'],result['progressive']['errors'])
        self.assert_failed(result,'prior_execution_tube')
        violation=result['progressive']['prior_execution_tube']['violations'][0]
        self.assertEqual(violation['bound_at_decision_m'],.08)
        self.assertEqual(violation['decision_frame'],108)

    def test_actual_nominal_handoff_uses_its_own_nav_curve_and_preserves_raw_input(self):
        e=self.evidence;row,item,nav,control,speed=e.nominal_handoff()
        self.assertNotEqual(item['xy'],row['xy'])
        self.assertGreater(len(item['geometry']),len(row['native_geometry']))
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        self.assertEqual(result['progressive']['rebuilt'][-1]['gate'],'handoff')
        self.assertEqual(result['progressive']['handoffs'],1)

    def test_nominal_handoff_cannot_invent_nav_steer_target_or_raw_diagnostics(self):
        for mutation in ('steer','speed','raw','geometry','source'):
            with self.subTest(mutation=mutation):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);row,item,nav,control,speed=e.nominal_handoff()
                proof=row['handoff']['nominal_execution']
                if mutation=='steer':proof['nominal_steer']+=.01
                elif mutation=='speed':proof['native_command_speed']+=.1
                elif mutation=='raw':proof['raw_native_bounds'][0][4][1]+=.01
                elif mutation=='geometry':item['geometry'][4][0]+=.001
                else:row['handoff']['execution_source']='unverified_nominal_execution'
                e.refresh_tracking()
                self.assert_failed(e.run(),'handoff_control_chain')

    def test_nominal_handoff_must_bind_actual_returned_nav_steer_and_config(self):
        e=self.evidence;row,item,nav,control,speed=e.nominal_handoff()
        control['returned_controls'][0]['steer']+=.01
        self.assert_failed(e.run(),'handoff_control_chain')
        control['returned_controls'][0]['steer']=nav['nominal_steer']
        e.identity['sha256'].pop('agent.yaml')
        self.assert_failed(e.run(),'handoff_control_chain')

    def test_nominal_handoff_uses_native_manager_default_braking_when_yaml_omits_it(self):
        e=self.evidence;row,item,nav,control,speed=e.nominal_handoff()
        self.assertEqual(row['handoff']['nominal_execution']['nominal_deceleration_mps2'],2.5)
        config=json.loads((e.folder/'agent.yaml').read_text())
        config['trust_risk']['multilevel'].pop('comfortable_deceleration')
        (e.folder/'agent.yaml').write_text(json.dumps(config))
        e.identity['sha256']['agent.yaml']=audit._digest(e.folder/'agent.yaml')
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])

    def test_first_nominal_handoff_window_and_next_inactive_tracking_use_real_nav_model(self):
        e=self.evidence;row,item,nav,control,speed=e.nominal_handoff()
        import math
        k=nav['executable_nominal_curvature']
        for index in range(1,5):
            s=.05*index
            pose=dict(x=.2+math.sin(k*s)/k,y=(1.-math.cos(k*s))/k,yaw=math.degrees(k*s))
            e.scene.append(dict(frame=112+index,t=1.2+.05*index,
                ego=dict(pose,ex=.5,ey=.2,speed=1.,transform=pose.copy())))
            held=copy.deepcopy(control);held.update(step=12+index,frame=112+index,
                provider='HELD_PREVIOUS',computed_provider='HELD_PREVIOUS')
            e.controls.append(held)
        # The next native L0 decision observes and consumes the true handoff
        # rollout once, even though the risk-field planner is now inactive.
        inactive=copy.deepcopy(row)
        inactive.update(step=16,now=1.4,gate='inactive',field_built=False,original_level=0,
            active_owned=False,trigger_level=0,stamps=dict(ego=1.4,rsu=1.),candidates=[],tracks=[])
        inactive.pop('handoff');e.frames.append(inactive)
        e.done.append(dict(state='INFERENCE_COMPLETED',step=16))
        packet=copy.deepcopy(e.timing[-1]);packet.update(step=16,consume_time=1.4,scheduled_release_time=1.4)
        packet['sensors']=[dict(source_time=1.,aoi_s=.4)];e.timing.append(packet)
        extra_speed=copy.deepcopy(speed);extra_speed['step']=16;extra_speed['decision']['step']=16;e.speed.append(extra_speed)
        extra_nav=copy.deepcopy(nav);extra_nav['step']=16;e.navigation.append(extra_nav)
        prediction=copy.deepcopy(e.predictions[-1]);prediction['context'].update(step=16,frame=116,ego_pose=pose)
        e.predictions.append(prediction)
        e.controls[-1].update(provider='METHOD',computed_provider='METHOD')
        e.refresh_tracking()
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        self.assertEqual(result['progressive']['prior_execution_tube']['checked_ticks'],8)
        sample=inactive['tracking']['samples'][-1]
        self.assertEqual(sample['source'],'executed_progressive_handoff')
        self.assertEqual(sample['previous_step'],12)
        self.assertNotEqual(item['xy'],row['xy'])

    def test_public_terminal_reference_preserves_goal_prefix_and_shared_coordinates(self):
        e=self.evidence;e.public_reference()
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        proof=result['progressive']['public_reference_provenance'][0]
        self.assertTrue(proof['published_goal_unchanged'])
        self.assertTrue(proof['shared_world_to_local_verified'])
        self.assertFalse(proof['independent_map_successor_query'])

    def test_exhausted_reference_recovers_only_original_route_and_map_support(self):
        e=self.evidence;row=e.recovered_public_reference()
        self.assertEqual(row['published_reference'],[])
        nav=row['terminal_reference_navigation']
        self.assertEqual(len(nav['points_navigation_xy']),3)
        installed=json.loads((e.folder/'M2_C1_navigation_control.identity.json').read_text())
        self.assertEqual(installed['points'],4)  # raw GPS rows, before NAV deduplication
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        proof=result['progressive']['public_reference_provenance'][0]
        self.assertTrue(proof['recovered'] and proof['navigation_exhaustion_verified'])
        self.assertFalse(proof['original_navigation_prefix_available'])
        self.assertFalse(proof['independent_map_successor_query'] or proof['independent_gnss_replay'])
        self.assertEqual(proof['actual_reference_points'],len(row['reference']))

    def test_recovered_reference_route_suffix_projection_sampling_and_goal_tampering_fail(self):
        for mutation in ('route_hash','goal','projection','near_end','heading','base_index','base_world',
                         'base_local','support','stations','sampled_world','local_reference','reference_hash','goal_flag','horizon_flag'):
            with self.subTest(mutation=mutation):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);row=e.recovered_public_reference();p=row['terminal_reference_recovery']
                if mutation=='route_hash':p['published_route_sha256']='forged'
                elif mutation=='goal':p['published_endpoint_world'][0]+=.1
                elif mutation=='projection':p['support_projection']['station_m']+=.1
                elif mutation=='near_end':p['maximum_endpoint_distance_m']=16.
                elif mutation=='heading':p['minimum_heading_dot']=0.
                elif mutation=='base_index':p['base_start_index']+=1
                elif mutation=='base_world':p['base_world_xyz'][0][0]+=.1
                elif mutation=='base_local':p['base_local'][0][0]+=.1
                elif mutation=='support':p['support_world_xy'][-1][0]+=.1
                elif mutation=='stations':p['sample_stations_m'][0]-=.1
                elif mutation=='sampled_world':p['sampled_world_xy'][0][0]+=.1
                elif mutation=='local_reference':row['reference'][0][0]+=.1
                elif mutation=='reference_hash':p['reference_sha256']='forged'
                elif mutation=='goal_flag':p['original_navigation_goal_unchanged']=False
                else:p['original_prediction_horizon_unchanged']=False
                self.assert_failed(e.run(),'public_reference_provenance')

    def test_recovery_requires_actual_same_frame_exhausted_bound_navigation_and_original_gps_route(self):
        for mutation in ('missing','unbound','requested_step','observed_step','points','hash','nonexhausted',
                         'rotation','mean','scale','route_hash','installed_count','installed_route'):
            with self.subTest(mutation=mutation):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);row=e.recovered_public_reference();p=row['terminal_reference_navigation']
                if mutation=='missing':row.pop('terminal_reference_navigation')
                elif mutation=='unbound':p['provider_bound']=False
                elif mutation=='requested_step':p['requested_step']=True
                elif mutation=='observed_step':p['observed_step']-=4
                elif mutation=='points':p['points_navigation_xy'][-1][0]+=.1
                elif mutation=='hash':p['points_sha256']='forged'
                elif mutation=='nonexhausted':
                    p['position_navigation_xy'][1]-=1.;p['remaining_m']=1.
                elif mutation=='rotation':p['rotation_navigation_local_to_navigation_xy']=[[0.,0.],[0.,0.]]
                elif mutation=='mean':p['gps_conversion_mean'][0]=1.
                elif mutation=='scale':p['gps_conversion_scale'][0]*=2.
                elif mutation=='route_hash':p['published_route_file_sha256']='forged'
                else:
                    path=e.folder/'M2_C1_navigation_control.identity.json';value=json.loads(path.read_text())
                    if mutation=='installed_count':value['points']=len(p['points_navigation_xy'])
                    else:value['route_sha256']='forged'
                    path.write_text(json.dumps(value))
                self.assert_failed(e.run(),'public_reference_provenance')

    def test_recovery_cannot_accept_partial_branch_junction_or_missing_lane_map_support(self):
        for mutation in ('branch','junction','lane','nested_mismatch'):
            with self.subTest(mutation=mutation):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);row=e.recovered_public_reference();p=row['terminal_reference_recovery']['map_extension']
                if mutation=='branch':p['reason']='ambiguous_public_successor'
                elif mutation=='junction':p['reason']='successor_is_junction'
                elif mutation=='lane':p['waypoint_lane_keys'].pop()
                else:row['terminal_map_support']['extension_arc_m']-=.1
                if mutation!='nested_mismatch':row['terminal_map_support']=copy.deepcopy(p)
                self.assert_failed(e.run(),'public_reference_provenance')

    def test_recovery_source_cannot_be_deleted_or_masquerade_as_native_reference(self):
        for mutation in ('delete_recovery','delete_all','native_prefix'):
            with self.subTest(mutation=mutation):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);row=e.recovered_public_reference()
                if mutation=='delete_recovery':row.pop('terminal_reference_recovery')
                elif mutation=='delete_all':row.pop('terminal_reference_recovery');row.pop('terminal_map_support')
                else:row['published_reference']=[[0.,.25],[0.,.5]]
                self.assert_failed(e.run(),'public_reference_provenance')

    def test_far_past_endpoint_zero_remaining_is_not_recovered_or_allowed_to_plan(self):
        import carla
        from test_progressive_backup import ProgressiveBackupTests
        from variants.progressive_l2.l2_field.public_map_reference import recover_terminal_reference
        row=self.evidence.recovered_public_reference();manager=ProgressiveBackupTests().manager()
        world=np.array([[-20.,0.,0.],[0.,0.,0.],[1.,0.,0.]])
        pose=carla.Transform(carla.Location(x=30.),carla.Rotation())
        result,proof=recover_terminal_reference(world,pose,None,manager._world_to_local)
        self.assertIsNone(result);self.assertEqual(proof['projected_remaining_m'],0.)
        row.update(field_built=False,terminal_reference_recovery=proof,terminal_map_support=None)
        row.pop('reference')
        transform=lambda points:manager._world_to_local(points,pose)
        *_,summary=audit._rebuild_terminal_recovery(row,world,np.array([30.,0.]),pose.get_forward_vector(),transform)
        self.assertFalse(summary['recovered'])
        row['reference']=[[0.,.25],[0.,.5]]
        with self.assertRaises(ValueError):
            audit._rebuild_terminal_recovery(row,world,np.array([30.,0.]),pose.get_forward_vector(),transform)

    def test_public_reference_goal_prefix_transform_and_lane_provenance_tampering_fails(self):
        for target in ('goal','prefix','transform','lane','distance'):
            with self.subTest(target=target):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);row=e.public_reference();proof=row['terminal_map_support']
                if target=='goal':proof['published_endpoint_world'][0]+=.1
                elif target=='prefix':row['reference'][0][0]+=.1
                elif target=='transform':row['reference'][-1][0]+=.1
                elif target=='lane':proof['waypoint_lane_keys'].pop()
                else:proof['extension_arc_m']+=.1
                self.assert_failed(e.run(),'public_reference_provenance')

    def test_unextended_reference_cannot_silently_add_points(self):
        e=self.evidence;row=e.public_reference();row['terminal_map_support']['extended']=False
        self.assert_failed(e.run(),'public_reference_provenance')

    def test_reference_direction_proof_promotes_transformed_axes_before_dot_norm(self):
        """P8 step540: a float32 norm spuriously produced a cosine above 1."""
        import carla
        from test_progressive_backup import ProgressiveBackupTests
        from variants.progressive_l2.l2_field.public_map_reference import extend_terminal_reference
        e=self.evidence;row=e.public_reference()
        pose=dict(x=209.9726104736328,y=-60.78666687011719,z=.033410072326660156,
            yaw=-88.41497039794922,pitch=.0008264528587460518,roll=.00013019039761275053)
        transform=carla.Transform(carla.Location(x=pose['x'],y=pose['y'],z=pose['z']),
            carla.Rotation(yaw=pose['yaw'],pitch=pose['pitch'],roll=pose['roll']))
        world=np.array([[210.2,-50.,0.],[210.00369262695312,-74.26788330078125,0.],
            [209.9920196533203,-75.26781463623047,0.]])
        published=np.array([[-.3713425431169183,14.227342869279136],
                            [-.3811606005718272,14.476809344277628]])
        points=[world[-1,:2].tolist(),[209.98910522460938,-75.51777648925781],
                [209.98619079589844,-75.76776123046875]]
        direction=world[-1,:2]-world[-2,:2]
        yaw=__import__('math').degrees(__import__('math').atan2(direction[1],direction[0]))
        waypoints=[]
        for point in points:
            waypoints.append(SimpleNamespace(transform=carla.Transform(carla.Location(x=point[0],y=point[1]),
                carla.Rotation(yaw=yaw)),lane_type=1,is_junction=False,road_id=34,section_id=0,lane_id=-3))
        for index,waypoint in enumerate(waypoints):
            waypoint.next=lambda distance,index=index:waypoints[index+1:index+2]
        road=SimpleNamespace(get_waypoint=lambda location,project_to_road=False:waypoints[0])
        manager=ProgressiveBackupTests().manager()
        reference,proof=extend_terminal_reference(published,world,transform,road,manager._world_to_local)
        self.assertTrue(proof['extended'])
        transformed=manager._world_to_local(world[-2:,:2],transform)
        a=published[-1]-published[-2];b=transformed[-1]-transformed[-2]
        wrong=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
        self.assertGreater(wrong,1.+1e-9)
        self.assertLessEqual(proof['reference_endpoint_direction_dot'],1.)
        row.update(published_reference=published.tolist(),reference=reference.tolist(),terminal_map_support=proof)
        e.predictions[0]['context']['ego_pose']=pose
        e.scene[0]['ego'].update(x=pose['x'],y=pose['y'],yaw=pose['yaw'],
            transform={key:pose[key] for key in ('x','y','yaw')})
        (e.folder/'navigation_route.json').write_text(json.dumps(dict(route=[
            dict(x=p[0],y=p[1],z=p[2]) for p in world])))
        e.identity['sha256']['navigation_route.json']=audit._digest(e.folder/'navigation_route.json')
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])

    def test_two_second_road_horizon_is_rebuilt_and_remote_failure_remains_diagnostic(self):
        e=self.evidence;record=e.road_horizon()
        record['full_geometry_road'].update(ok=False,reason='body_crosses_forbidden_boundary',sample=25)
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        rebuilt=result['progressive']['road_horizon_rebuilt'][0]
        self.assertFalse(rebuilt['full_geometry_road_ok'])
        self.assertEqual(rebuilt['maximum_progress_m'],2.5)
        self.assertEqual(rebuilt['remote_support_m'],9.5)

    def test_complete_body_surface_geometry_counts_and_pinned_source_are_rebuilt(self):
        e=self.evidence;e.driving_surface()
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        summary=result['progressive']['driving_surface_summary']
        self.assertTrue(result['progressive']['driving_surface_required'])
        self.assertTrue(summary['source_pinned'])
        self.assertEqual(summary['selected_certificates'],1)
        self.assertEqual(summary['advisory_backup_certificates'],1)
        self.assertGreater(summary['query_requests'],summary['actual_raw_map_queries'])
        self.assertFalse(summary['independent_map_query'])

    def test_native_true_does_not_excuse_a_real_full_body_corner_surface_failure(self):
        e=self.evidence;record=e.driving_surface(mode='outside_corner')
        self.assertTrue(record['road']['ok'] and record['nominal_road']['ok'])
        self.assertFalse(record['driving_surface']['ok'])
        self.assertEqual(e.surface_component(record)['failure']['reason'],'outside_driving_surface')
        result=e.run()
        self.assertTrue(result['checks']['selected_road_checks'])
        self.assert_failed(result,'driving_surface_rebuilt')

    def test_driving_surface_may_cross_junction_boundary_but_cannot_accept_wrong_height(self):
        e=self.evidence;e.driving_surface(mode='mixed_junction')
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        other=Evidence(temp.name);record=other.driving_surface(mode='height')
        self.assertEqual(other.surface_component(record)['failure']['reason'],'wrong_driving_surface_elevation')
        self.assert_failed(other.run(),'driving_surface_rebuilt')

    def test_full_surface_false_advisory_backup_remains_false_without_vetoing_certified_motion(self):
        e=self.evidence;record=e.driving_surface(mode='side_hole',brake_curve=True)
        self.assertTrue(record['driving_surface']['ok'])
        self.assertFalse(record['brake']['driving_surface']['ok'])
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        self.assertEqual(result['progressive']['advisory_backup_surface_false'],1)
        self.assertEqual(result['progressive']['driving_surface_summary']['backup_false'],1)

    def test_actual_emergency_surface_false_is_recorded_and_never_rewrites_safe_true(self):
        e=self.evidence;brake=e.executed();row=e.frames[0]
        row.update(gate='field_emergency',level=3,speed=0.,final='keep+emergency_stop',
            emergency_candidate=brake,xy=copy.deepcopy(brake['xy']),candidates=[])
        e.speed[0].update(command_speed_mps=0.,input_waypoints=[[x,-y] for x,y in row['xy']])
        e.speed[0]['decision']['level']=3
        e.controls[1]['returned_controls'][0].update(steer=-.02,brake=1.,throttle=0.)
        e.navigation[0].update(applied_steer=-.02,brake=1.,throttle=0.)
        e.result['safe']=False;e.driving_surface(mode='outside_corner')
        self.assertFalse(brake['driving_surface']['ok'])
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        self.assertEqual(result['progressive']['emergency_surface_false'],1)
        self.assertEqual(result['progressive']['driving_surface_summary']['emergency_false'],1)
        self.assertFalse(result['safe'])

    def test_new_surface_source_marker_and_every_actual_or_backup_certificate_are_mandatory(self):
        for mutation in ('selected','backup','frame_marker','source','resolver_source'):
            with self.subTest(mutation=mutation):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);record=e.driving_surface()
                if mutation=='selected':record.pop('driving_surface')
                elif mutation=='backup':record['brake'].pop('driving_surface')
                elif mutation=='frame_marker':e.frames[0]['physical_body_driving_surface_required']=False
                elif mutation=='source':e.identity['sha256'].pop('l2_field/driving_surface.py')
                else:
                    name='l2_field/bypass.py';path=e.folder/name
                    path.write_text(path.read_text().replace('return neighbour','return near',1))
                    e.identity['sha256'][name]=audit._digest(path)
                self.assert_failed(e.run(),'driving_surface_rebuilt')

    def test_surface_cannot_change_contact_prefix_headings_extent_clock_or_query_geometry(self):
        for mutation in ('maximum','prefix','poses','extent','clock','timestamp','center','heading','grid_hash','query_hash','resolver',
                         'grid_layout','grid_origin','inside_rule','world_indices','boundary_count'):
            with self.subTest(mutation=mutation):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);p=e.surface_component(e.driving_surface());body=p['body_checks'][0]
                if mutation=='maximum':p['maximum_progress_m']-=.1
                elif mutation=='prefix':p['road_prefix'][-1][1]-=.1
                elif mutation=='poses':
                    p['local_poses'][1][2]+=.01;p['local_poses_sha256']=audit._road_array_hash(p['local_poses'])
                elif mutation=='extent':p['checked_extent'][1]-=.05
                elif mutation=='clock':p['profile_spacing_s']=.2
                elif mutation=='timestamp':p['timestamp']+=.05
                elif mutation=='center':body['world_center'][0]+=.01
                elif mutation=='heading':body['world_heading']=[0.,1.]
                elif mutation=='grid_hash':body['grid_sha256']='forged'
                elif mutation=='query_hash':body['query_points_sha256']='forged'
                elif mutation=='resolver':p['resolver']['context_unchanged']=False
                elif mutation=='grid_layout':p['grid_layout']='rounded_arbitrary_point_proxy'
                elif mutation=='grid_origin':p['world_grid_origin_xy'][0]=.05
                elif mutation=='inside_rule':p['inside_rule']='expanded_cell_proxy'
                elif mutation=='world_indices':body['world_index_range'][0]+=1
                else:body['boundary_query_points']-=1
                self.assert_failed(e.run(),'driving_surface_rebuilt')

    def test_surface_query_cache_driving_height_and_complete_pose_counts_cannot_be_forged(self):
        for mutation in ('requests','cache','raw','driving','height','truncate','body_cache'):
            with self.subTest(mutation=mutation):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);p=e.surface_component(e.driving_surface());body=p['body_checks'][0]
                if mutation=='requests':body['query_requests']-=1
                elif mutation=='cache':body['query_cache_hits']=body['query_requests']+1
                elif mutation=='raw':body['actual_raw_map_queries']=0
                elif mutation=='driving':body['driving_queries']-=1
                elif mutation=='height':body['maximum_z_error_m']=.6
                elif mutation=='truncate':p['body_checks'].pop();p['poses_checked']-=1
                else:body['body_cache_hit']=True
                self.assert_failed(e.run(),'driving_surface_rebuilt')

    def test_failed_surface_query_is_rebuilt_without_inventing_unqueried_driving_points(self):
        for mutation in ('point','index','lookup','fake_ok'):
            with self.subTest(mutation=mutation):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);record=e.driving_surface(mode='side_hole',brake_curve=True)
                p=e.surface_component(record['brake']);body=p['body_checks'][-1]
                if mutation=='point':body['failure']['world_xy'][0]+=.01
                elif mutation=='index':body['failure']['query_index']+=1
                elif mutation=='lookup':body['failure']['lookup']['driving']=True
                else:p['ok']=True
                if mutation!='fake_ok':p['failure']=dict(pose_index=body['index'],**copy.deepcopy(body['failure']))
                self.assert_failed(e.run(),'driving_surface_rebuilt')

    def test_real_nav_handoff_requires_the_same_mandatory_surface_certificate(self):
        e=self.evidence;row,record,*_=e.nominal_handoff();e.driving_surface()
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        self.assertEqual(result['progressive']['driving_surface_summary']['handoff_certificates'],1)
        record.pop('driving_surface')
        self.assert_failed(e.run(),'driving_surface_rebuilt')

    def test_origin_tracking_ring_recovery_keeps_full_physical_and_collision_extents(self):
        e=self.evidence;record=e.driving_surface(mode='origin_tracking_clip');proof=record['driving_surface']
        self.assertTrue(proof['physical']['ok']);self.assertFalse(proof['tracking_effective']['ok'])
        self.assertTrue(proof['ok']);self.assertEqual(proof['mode'],'initial_tracking_margin_recovery')
        self.assertEqual(proof['physical']['checked_extent'],e.frames[0]['physical_ego_extent'])
        self.assertEqual(proof['tracking_effective']['checked_extent'],e.frames[0]['ego_extent'])
        self.assertIsNone(proof['tracking_effective']['planned_query_points'])
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        summary=result['progressive']['driving_surface_summary']
        self.assertEqual(summary['selected_recovery_certificates'],1)
        self.assertIsNone(summary['planned_query_points'])
        self.assertGreater(summary['known_planned_query_points_total'],0)
        self.assertGreater(summary['unmaterialized_certificates'],0)

    def test_future_tracking_failure_cannot_use_origin_recovery(self):
        e=self.evidence;record=e.driving_surface(mode='future_tracking_clip');proof=record['driving_surface']
        self.assertTrue(proof['physical']['ok']);self.assertFalse(proof['tracking_effective']['ok'])
        self.assertGreater(proof['tracking_effective']['failure']['pose_index'],0)
        self.assertFalse(proof['ok']);self.assertEqual(proof['mode'],'rejected')
        self.assert_failed(e.run(),'driving_surface_rebuilt')
        proof.update(ok=True,mode='initial_tracking_margin_recovery',reason='physical_complete_initial_tracking_ring_clip')
        proof['recovery']['eligible']=True
        self.assert_failed(e.run(),'driving_surface_rebuilt')

    def test_recovery_scope_ring_tolerance_and_component_roles_cannot_be_relabelled(self):
        for mutation in ('mode','tolerance','inside_physical','ring_coordinates','role','physical_extent','tracking_extent'):
            with self.subTest(mutation=mutation):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);record=e.driving_surface(mode='origin_tracking_clip');p=record['driving_surface']
                if mutation=='mode':p.update(mode='effective_complete',reason='physical_and_tracking_effective_body_certified')
                elif mutation=='tolerance':p['recovery']['containment_numeric_tolerance_m']=1e-9
                elif mutation=='inside_physical':p['recovery']['physical_contains_failure_point']=True
                elif mutation=='ring_coordinates':p['recovery']['point_origin_body_xy'][1]=0.
                elif mutation=='role':p['physical']['extent_role']='tracking_effective'
                elif mutation=='physical_extent':p['physical']['checked_extent'][1]-=.01
                else:p['tracking_effective']['checked_extent']=list(e.frames[0]['physical_ego_extent'])
                self.assert_failed(e.run(),'driving_surface_rebuilt')

    def test_lazy_negative_counts_are_unknown_not_zero_and_positive_counts_must_be_complete(self):
        for mutation in ('negative_zero','negative_materialized','materialized_count','positive_unknown'):
            with self.subTest(mutation=mutation):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);record=e.driving_surface(mode='origin_tracking_clip');p=record['driving_surface']
                if mutation=='negative_zero':p['tracking_effective']['planned_query_points']=0
                elif mutation=='negative_materialized':p['tracking_effective']['planned_grid_materialized']=True
                elif mutation=='materialized_count':p['tracking_effective']['materialized_query_points']-=1
                else:p['physical']['planned_query_points']=None
                self.assert_failed(e.run(),'driving_surface_rebuilt')

    def test_actual_selected_and_backup_cannot_use_oldroad_rejection_skip_wrapper(self):
        for role in ('selected','backup'):
            with self.subTest(role=role):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);record=e.driving_surface()
                if role=='backup':record=record['brake']
                record['driving_surface']=dict(contract=audit.DRIVING_SURFACE_CONTRACT,ok=False,mode='rejected',
                    reason='not_executed_old_road_rejected',physical=None,tracking_effective=None)
                self.assert_failed(e.run(),'driving_surface_rebuilt')

    def test_old_v1_surface_keeps_effective_extent_semantics_without_claiming_physical_certification(self):
        e=self.evidence;record=e.driving_surface();legacy=copy.deepcopy(record['driving_surface']['tracking_effective'])
        legacy.update(contract=audit.DRIVING_SURFACE_CONTRACT_V1,
            effective_extent=legacy.pop('checked_extent'),reason='all_sampled_effective_body_points_driving',
            scope='discrete complete-prefix poses and whole effective-body grids; not continuous polygon containment')
        for key in ('extent_role','planned_grid_materialized','materialized_grid_points','materialized_query_points'):
            legacy.pop(key)
        old=copy.deepcopy(record);old['driving_surface']=legacy
        function,_=audit._load_contact(e.folder,e.identity)
        rebuilt=audit._rebuild_driving_surface(e.frames[0],old,e.predictions[0]['context']['ego_pose'],
            function.__globals__['_model'])
        self.assertTrue(rebuilt['surface_ok'])
        self.assertEqual(rebuilt['mode'],'legacy_tracking_effective_v1')
        self.assertIsNone(rebuilt['physical_surface_ok'])
        record['driving_surface']=legacy
        self.assert_failed(e.run(),'driving_surface_rebuilt')

    def test_road_horizon_cannot_shorten_actual_maximum_or_drop_geometry_vertices(self):
        for change in ('maximum','points','hash','scope','original'):
            with self.subTest(change=change):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);record=e.road_horizon()
                if change=='maximum':record['road_horizon']['maximum_progress_m']-=.1
                elif change=='points':record['road_points']=[record['road_points'][0],record['road_points'][-1]]
                elif change=='hash':record['road_horizon']['input_sha256']['fast']='forged'
                elif change=='scope':record['road']['scope']='unchecked_clock_knots_only'
                else:record.pop('full_geometry_road')
                self.assert_failed(e.run(),'road_horizon_rebuilt')

    def test_road_horizon_keeps_separate_nominal_and_bounds_as_hard_requirements(self):
        for component in ('nominal','slow','fast'):
            with self.subTest(component=component):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);record=e.road_horizon()
                if component=='nominal':record['nominal_road']['ok']=False
                else:record['execution_bounds_road'][0 if component=='slow' else 1]['ok']=False
                result=e.run()
                self.assertTrue(result['checks']['road_horizon_rebuilt'])
                self.assert_failed(result,'selected_road_checks')

    def test_full_road_prefix_rebuild_preserves_bend_skipped_by_all_clock_chords(self):
        from variants.progressive_l2.l2_field.road_horizon import execution_road_prefix
        xy=np.zeros((10,2));xy[-1]=[1.,1.6]
        record=dict(geometry=[[0.,1.],[1.,1.],[1.,2.],[2.,2.]],xy=xy.tolist(),
                    execution_bounds=[xy.tolist(),xy.tolist()])
        prefix,proof=execution_road_prefix(audit._candidate(record),.2)
        record['road_horizon']=proof
        rebuilt,_=audit._rebuild_road_horizon(record,.2)
        np.testing.assert_array_equal(rebuilt,prefix)
        self.assertTrue(np.any(np.all(rebuilt==[1.,1.],axis=1)))
        record['road_horizon']['road_points']=[[0.,0.],[1.,1.6]]
        record['road_horizon']['road_points_sha256']=audit._road_array_hash(record['road_horizon']['road_points'])
        with self.assertRaises(ValueError):audit._rebuild_road_horizon(record,.2)

    def test_sampled_junction_road_is_rebuilt_without_relabelling_native_false(self):
        e=self.evidence;record=e.junction_road()
        self.assertFalse(record['native_nominal_road']['ok'])
        self.assertTrue(record['nominal_road']['ok'])
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        rebuilt=result['progressive']['junction_road_rebuilt']
        self.assertEqual(len(rebuilt),4)
        self.assertGreater(sum(r['accepted_grid_points'] for r in rebuilt),0)
        self.assertTrue(all(r['independent_map_query'] is False for r in rebuilt))

    def test_float32_junction_heading_needs_the_exact_local_map_witness(self):
        import carla
        path=audit.ROOT/'experiments/trustrisk_main_completion_20261028_r4/Town05_geometry.xodr'
        data=path.read_bytes();digest=hashlib.sha256(data).hexdigest()
        road_map=carla.Map('Town05',data.decode())
        def load():return road_map,digest
        cases=[([-195.6716862155958,98.26650670368555],[.5131621162344108,.8582917001007415],1.000000014598564),
               ([-195.56636179801913,98.5175935318393],[.48811043015028854,.8727818788096487],1.0000000226321304)]
        for center,heading,raw in cases:
            witness=audit._recheck_rounded_junction_dot(load,center,.05,heading,562,raw)
            self.assertEqual(witness['center_lane'],[706,0,1])
            self.assertEqual(witness['raw_dot'],raw)
            self.assertTrue(.99999999<witness['normalized_dot']<=1.)
            for loader,junction,value in ((None,562,raw),(load,563,raw),(load,562,raw+1e-12),(load,562,1.001)):
                with self.assertRaises(ValueError):
                    audit._recheck_rounded_junction_dot(loader,center,.05,heading,junction,value)

    def test_opposing_junction_heading_still_fails_the_original_forward_cutoff(self):
        e=self.evidence;record=e.junction_road()
        body=record['nominal_road']['junction_union']['body_checks'][0]
        body['public_route']['heading_dot_lane']=.24999999
        self.assert_failed(e.run(),'junction_road_rebuilt')

    def test_known_wrapped_junction_adapter_keeps_native_diagnostics_and_rebuilds_sources(self):
        e=self.evidence;record=e.junction_road(wrapped=True)
        self.assertFalse(record['native_nominal_road']['ok'])
        self.assertTrue(record['nominal_road']['ok'])
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        rebuilt=result['progressive']['junction_road_rebuilt']
        self.assertTrue(rebuilt)
        for entry in rebuilt:
            adapter=entry['native_adapter']
            self.assertEqual(adapter['kind'],'adaptive_bypass_lane_footprint')
            self.assertTrue(adapter['source_identity_rebuilt'])
            self.assertTrue(adapter['guard_map_is_validator_map'])
            self.assertTrue(adapter['context_restored'])
            self.assertFalse(adapter['independent_map_query'])

    def test_new_adapter_cannot_omit_identity_or_change_closure_map_or_context(self):
        mutations=dict(native_source_sha256='forged',wrapper_source_sha256='forged',
            lane_footprint_map_source_sha256='forged',runtime_code_identity_checked=False,
            wrapper_closed_over_native=False,guard_map_is_validator_map=False,
            map_context_kind='raw_map',context_restored=False,kind='unknown_adapter',
            contract='unknown_contract')
        for key in list(mutations)+['omit','extra']:
            with self.subTest(key=key):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);record=e.junction_road(wrapped=True)
                road=record['nominal_road']
                if key=='omit':road.pop('native_adapter')
                elif key=='extra':road['native_adapter']['unverified_map_shortcut']=True
                else:road['native_adapter'][key]=mutations[key]
                self.assert_failed(e.run(),'junction_road_rebuilt')

    def test_progressive_map_adapter_identity_is_required_but_legacy_absence_remains_optional(self):
        e=self.evidence;record=e.junction_road();road=record['nominal_road']
        self.assertEqual(road['native_adapter']['kind'],'progressive_lane_footprint')
        self.assertEqual(road['native_adapter']['contract'],audit.NATIVE_ADAPTER_CONTRACT)
        self.assertIsNone(road['native_adapter']['wrapper_source_sha256'])
        self.assertIsNone(road['native_adapter']['wrapper_closed_over_native'])
        self.assertEqual(road['native_adapter']['lane_footprint_map_source_sha256'],audit.LANE_FOOTPRINT_MAP_SHA256)
        self.assertEqual(road['native_adapter']['map_context_kind'],'LaneFootprintMap')
        road.pop('native_adapter')
        self.assert_failed(e.run(),'junction_road_rebuilt')
        # Archived P11 source has no adapter contract: its original evidence
        # remains valid without retroactively claiming this new source check.
        self.assertIsNone(audit._rebuild_native_adapter(road,e.folder,e.identity,False,{}))

    def test_progressive_adapter_cannot_downgrade_to_raw_v1_or_omit_map_identity(self):
        for mutation in ('contract','kind','map_hash','map_context','closure'):
            with self.subTest(mutation=mutation):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);record=e.junction_road();adapter=record['nominal_road']['native_adapter']
                if mutation=='contract':adapter['contract']=audit.NATIVE_ADAPTER_CONTRACT_V1
                elif mutation=='kind':adapter['kind']='raw_native'
                elif mutation=='map_hash':adapter['lane_footprint_map_source_sha256']=None
                elif mutation=='map_context':adapter['map_context_kind']='raw_map'
                else:adapter['wrapper_closed_over_native']=True
                self.assert_failed(e.run(),'junction_road_rebuilt')

    def test_v1_adapter_metadata_remains_versioned_and_cannot_claim_v2_resolver(self):
        e=self.evidence;record=e.junction_road();road=copy.deepcopy(record['nominal_road'])
        road['native_adapter'].update(contract=audit.NATIVE_ADAPTER_CONTRACT_V1,kind='raw_native',
            lane_footprint_map_source_sha256=None,map_context_kind='raw_map')
        rebuilt=audit._rebuild_native_adapter(road,e.folder,e.identity,audit.NATIVE_ADAPTER_CONTRACT_V1,{})
        self.assertEqual(rebuilt['contract'],audit.NATIVE_ADAPTER_CONTRACT_V1)
        self.assertEqual(rebuilt['kind'],'raw_native')
        road['native_adapter'].update(kind='progressive_lane_footprint',
            lane_footprint_map_source_sha256=audit.LANE_FOOTPRINT_MAP_SHA256,map_context_kind='LaneFootprintMap')
        with self.assertRaises(ValueError):
            audit._rebuild_native_adapter(road,e.folder,e.identity,audit.NATIVE_ADAPTER_CONTRACT_V1,{})

    def test_progressive_adapter_rebuilds_map_class_even_without_adaptive_wrapper(self):
        e=self.evidence;e.junction_road()
        name='l2_field/bypass.py';path=e.folder/name
        path.write_text(path.read_text().replace('return neighbour','return near',1))
        e.identity['sha256'][name]=audit._digest(path)
        result=e.run()
        self.assertTrue(result['checks']['staged_identity'])
        self.assert_failed(result,'junction_road_rebuilt')

    def test_progressive_null_lookup_resolution_keeps_raw_false_without_junction_overrides(self):
        for gap,reason in ((True,'outside_driving_lane'),('body','body_leaves_driving_surface')):
            with self.subTest(reason=reason):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);record=e.junction_road(null_gap=gap)
                self.assertFalse(record['native_nominal_road']['ok'])
                self.assertEqual(record['native_nominal_road']['reason'],reason)
                self.assertTrue(record['nominal_road']['ok'])
                self.assertEqual(record['nominal_road']['junction_union']['accepted_boundary_overrides'],0)
                result=e.run()
                self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
                rebuilt=result['progressive']['junction_road_rebuilt']
                self.assertEqual(len(rebuilt),5)
                self.assertTrue(all(r['native_reconciliation']=='pinned_progressive_null_lookup_resolution' for r in rebuilt))

    def test_progressive_null_resolution_cannot_relabel_direction_boundary_permission_or_map_failure(self):
        for reason in ('opposes_lane_direction','forbidden_lane_transition','body_crosses_forbidden_boundary',
                       'boundary_overlap_not_recovering','map_validation_unavailable','unknown_reason'):
            with self.subTest(reason=reason):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);record=e.junction_road(null_gap=True)
                record['native_nominal_road']['reason']=reason
                self.assert_failed(e.run(),'junction_road_rebuilt')

    def test_null_resolution_requires_complete_derived_samples_and_original_lookup_site(self):
        for mutation in ('derived_samples','derived_reason','original_sample','explicit_boundary'):
            with self.subTest(mutation=mutation):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);record=e.junction_road(null_gap=True)
                road=record['nominal_road'];original=record['native_nominal_road']
                if mutation=='derived_samples':road['samples']-=1
                elif mutation=='derived_reason':road['reason']='unchecked_source_identity_shortcut'
                elif mutation=='original_sample':original['sample']=road['samples']
                else:original['boundary']=dict(type='solid',lane_change='none')
                self.assert_failed(e.run(),'junction_road_rebuilt')

    def test_old_or_adaptive_adapter_cannot_claim_new_raw_null_resolution(self):
        e=self.evidence;record=e.junction_road(wrapped=True,null_gap=True)
        self.assertTrue(record['native_nominal_road']['ok'])
        self.assertEqual(record['nominal_road']['junction_union']['accepted_boundary_overrides'],0)
        record['native_nominal_road'].update(ok=False,reason='outside_driving_lane',sample=0)
        self.assert_failed(e.run(),'junction_road_rebuilt')
        rebuilt=dict(available=True,path_samples=3,accepted_overrides=0)
        road=dict(ok=True,reason='sampled_driving_and_boundaries',samples=3)
        original=dict(ok=False,reason='outside_driving_lane',sample=0)
        for kind in ('raw_native','adaptive_bypass_lane_footprint'):
            adapter=dict(contract=audit.NATIVE_ADAPTER_CONTRACT_V1,kind=kind,
                source_identity_rebuilt=True,guard_map_is_validator_map=True,context_restored=True)
            with self.assertRaises(ValueError):audit._reconcile_native_road(road,original,rebuilt,adapter)

    def test_null_resolution_metadata_cannot_override_a_failed_current_hard_road(self):
        e=self.evidence;record=e.junction_road(null_gap=True)
        record['nominal_road']['ok']=False
        result=e.run()
        self.assertTrue(result['checks']['junction_road_rebuilt'],result['progressive']['errors'])
        self.assert_failed(result,'selected_road_checks')

    def test_adapter_independently_hashes_frozen_wrapper_and_map_class_not_just_metadata(self):
        for mutation in ('wrapper','map_class','unpinned','constant'):
            with self.subTest(mutation=mutation):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);e.junction_road(wrapped=True)
                name='l2_field/bypass.py';path=e.folder/name
                if mutation=='wrapper':
                    path.write_text(path.read_text().replace('return road_check(owner,points,ego)',
                                                            'return dict(ok=True)',1))
                elif mutation=='map_class':
                    path.write_text(path.read_text().replace('return neighbour','return near',1))
                elif mutation=='unpinned':e.identity['sha256'].pop(name)
                else:
                    name='l2_field/junction_road.py';path=e.folder/name
                    path.write_text(path.read_text().replace(audit.ADAPTIVE_ROAD_WRAPPER_SHA256,'forged',1))
                if mutation!='unpinned':e.identity['sha256'][name]=audit._digest(path)
                result=e.run()
                self.assertTrue(result['checks']['staged_identity'])
                self.assert_failed(result,'junction_road_rebuilt')

    def test_unavailable_adapter_context_failure_is_retained_as_false_diagnostic(self):
        e=self.evidence;record=e.junction_road(wrapped=True)
        road=dict(ok=False,reason='junction_road_validation_unavailable',
            contract='junction_connector_road_samples_v1',
            native_adapter=copy.deepcopy(record['nominal_road']['native_adapter']))
        road['native_adapter'].update(guard_map_is_validator_map=False,context_restored=False)
        rebuilt=audit._rebuild_native_adapter(road,e.folder,e.identity,audit.NATIVE_ADAPTER_CONTRACT,{})
        self.assertFalse(rebuilt['guard_map_is_validator_map'])
        self.assertFalse(rebuilt['context_restored'])
        self.assertFalse(audit._rebuild_junction_road(road,None,None,None,None)['available'])
        road['ok']=True
        with self.assertRaises(ValueError):audit._rebuild_junction_road(road,None,None,None,None)

    def test_junction_grid_hash_map_counts_boundary_and_route_tampering_fail(self):
        for mutation in ('grid_hash','map_count','boundary','corridor','body_pose','extent'):
            with self.subTest(mutation=mutation):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);record=e.junction_road()
                union=record['nominal_road']['junction_union'];body=union['body_checks'][0]
                if mutation=='grid_hash':body['grid_sha256']='forged'
                elif mutation=='map_count':body['driving_points']-=1
                elif mutation=='boundary':union['overrides'][0]['boundary_type']='solid'
                elif mutation=='corridor':body['public_route']['lateral_error_m']+=.1
                elif mutation=='body_pose':body['body_pose']['center'][0]+=.01
                else:body['body_pose']['half_width_m']=.1
                self.assert_failed(e.run(),'junction_road_rebuilt')

    def test_junction_override_cannot_use_another_junction_or_omit_grid_geometry(self):
        e=self.evidence;record=e.junction_road()
        union=record['road']['junction_union'];body=union['body_checks'][0]
        body['lane_counts'][0]['junction_id']+=1
        self.assert_failed(e.run(),'junction_road_rebuilt')
        body['lane_counts'][0]['junction_id']=body['junction_id']
        union['overrides'][0].pop('body_check_index')
        self.assert_failed(e.run(),'junction_road_rebuilt')

    def test_junction_road_requires_original_false_diagnostics_and_actual_input_binding(self):
        e=self.evidence;record=e.junction_road()
        original=record.pop('native_nominal_road')
        self.assert_failed(e.run(),'junction_road_rebuilt')
        record['native_nominal_road']=original
        record['nominal_road']['input_points_sha256']='another_trajectory'
        self.assert_failed(e.run(),'junction_road_rebuilt')

    def test_unavailable_junction_false_remains_an_unproved_diagnostic(self):
        record=dict(contract='junction_connector_road_samples_v1',ok=False,
                    reason='junction_road_validation_unavailable',detail='current route unavailable')
        proof=audit._rebuild_junction_road(record,None,None,None,None)
        self.assertFalse(proof['available'])
        self.assertEqual(proof['accepted_overrides'],0)
        record['ok']=True
        with self.assertRaises(ValueError):audit._rebuild_junction_road(record,None,None,None,None)

    def test_failed_junction_bodies_keep_partial_or_absent_grid_without_becoming_overrides(self):
        from types import MethodType
        from test_progressive_junction_road import JunctionRoadTests,validate_road
        from test_progressive_backup import fixtures
        for reason in ('partial_grid','public_corridor'):
            with self.subTest(reason=reason):
                manager,actor,points,reference=JunctionRoadTests().fixture(other=reason=='partial_grid')
                manager._local_to_world=MethodType(fixtures.native.MultiLevelDecisionManager._local_to_world,manager)
                if reason=='public_corridor':reference=reference+[5.,0.]
                road=validate_road(manager,points,actor,reference)
                self.assertFalse(road['ok'])
                road['execution_extent_used']=[1.,1.]
                pose=dict(x=0.,y=0.,z=0.,yaw=0.,pitch=0.,roll=0.)
                rebuilt=audit._rebuild_junction_road(road,points,reference,pose,np.array([.5,.2]))
                self.assertTrue(rebuilt['available'])
                self.assertEqual(rebuilt['accepted_overrides'],0)
                self.assertEqual(rebuilt['accepted_grid_points'],0)
                body=road['junction_union']['body_checks'][0]
                self.assertFalse(body['accepted'])
                if reason=='partial_grid':
                    self.assertLess(body['same_junction_points'],body['grid_points'])
                    body['grid_sha256']='forged_even_for_failed_grid'
                    with self.assertRaises(ValueError):audit._rebuild_junction_road(road,points,reference,pose,np.array([.5,.2]))
                else:self.assertNotIn('grid_points',body)


if __name__=='__main__':
    unittest.main()
