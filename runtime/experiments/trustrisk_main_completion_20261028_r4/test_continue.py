import hashlib,importlib.util,json,sys,tempfile,types,unittest
from pathlib import Path
from unittest import mock
HERE=Path(__file__).resolve().parent


class ContinuationTests(unittest.TestCase):
    def test_new_hazard_clock_obeys_live_permission_and_fixed_delay(self):
        sys.path.insert(0,str(HERE/'reference_runtime'))
        import witness_driver as wd
        case=json.loads((HERE/'risk_sources/GHO_M20_A/site.json').read_text())
        driver=wd.Driver(case);driver.delay=.4
        gate=types.SimpleNamespace(open=False)
        driver.gate=types.SimpleNamespace(advance=lambda *a:dict(open=gate.open))
        driver.projector=types.SimpleNamespace(locate=lambda *a:(0.,0.))
        driver.follower=types.SimpleNamespace(command=lambda state,speed,brake:(dict(throttle=0. if brake else .7,brake=1. if brake else 0.,steer=0.),0.,0.,False))
        row=dict(frame=1,elapsed=10.,ego_s=0.,target_s=0.,staging=False,ego={},target={})
        with mock.patch.object(wd,'reference_action',return_value=(case['ego_speed_mps'],True,'GT_WAIT_CLEAR')):
            cmd,info=driver.command(row)
            self.assertIsNone(info['hazard_clock']);self.assertEqual(cmd['brake'],0.)
            gate.open=True;row.update(frame=2,elapsed=11.)
            cmd,info=driver.command(row);self.assertEqual(info['latency_phase'],'DELAY');self.assertEqual(cmd['brake'],0.)
            row.update(frame=3,elapsed=11.35);cmd,info=driver.command(row);self.assertEqual(cmd['brake'],0.)
            row.update(frame=4,elapsed=11.4);cmd,info=driver.command(row);self.assertEqual(cmd['brake'],1.);self.assertEqual(info['hazard_clock']['elapsed'],11.)
        sys.path.pop(0)

    def test_first_visible_but_nonhazardous_target_does_not_start_clock(self):
        sys.path.insert(0,str(HERE/'reference_runtime'))
        import witness_driver as wd
        case=json.loads((HERE/'risk_sources/GHO_M20_A/site.json').read_text());d=wd.Driver(case);d.delay=.4
        d.gate=types.SimpleNamespace(advance=lambda *a:dict(open=True));d.projector=types.SimpleNamespace(locate=lambda *a:(0.,0.))
        d.follower=types.SimpleNamespace(command=lambda *a:({},0.,0.,False))
        with mock.patch.object(wd,'reference_action',return_value=(case['ego_speed_mps'],False,'GT_WAIT_CLEAR')):
            _,info=d.command(dict(frame=1,elapsed=7.,ego_s=0.,staging=False,ego={},target={}))
            self.assertIsNone(info['hazard_clock'])
        sys.path.pop(0)

    def test_reserved_layout_has_exit_tail_and_real_spatial_separation(self):
        sys.path.insert(0,str(HERE/'methods'));from motion import lengths
        c=json.loads((HERE/'heldout_runtime/cases/GHO_LAYOUT_01.json').read_text());old=c['previous_failed_conflict']
        self.assertGreaterEqual(((old['x']-c['origin']['x'])**2+(old['y']-c['origin']['y'])**2)**.5,34.9)
        self.assertGreater(lengths(c['ego_path'])[-1]-c['post_turn_gate_ego_s'],20.)
        self.assertEqual(c['walker_spawn_lift_m'],1.2)
        sys.path.pop(0)

    def test_migration_rejects_a_changed_public_route(self):
        import shutil
        import import_release as ir
        from suite_io import write
        with tempfile.TemporaryDirectory() as td:
            base=Path(td);prior=base/'prior';runtime=base/'runtime';out=base/'out';out.mkdir()
            lock=json.loads((HERE/'METHOD_LOCK.json').read_text())
            for n in lock['modules']:
                for dest in [runtime/n,prior/'freeze/runtime'/n]:
                    dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(HERE/'methods'/n,dest)
            job=dict(job_id='A_M0_C0',candidate_id='A');value=dict(job=job,endpoint=dict(errors=[]))
            screen=dict(accepted=True,gps_route=[dict(lat=0.,lon=0.)],route=[dict(x=0.,y=0.)])
            write(prior/'formal_recovery/A_M0_C0/native_route_preflight.json',screen)
            write(prior/'formal_recovery/state.json',dict(records=dict(A_M0_C0=value)))
            write(runtime/'PUBLISHED_ROUTES/A.json',screen)
            state=dict(records=dict(A_M0_C0=value))
            with mock.patch.object(ir,'accept',return_value=({},state)):
                self.assertEqual(ir.formal_records(prior,out,[job],runtime)['A_M0_C0'],value)
                screen['gps_route'][0]['lat']=1.;write(runtime/'PUBLISHED_ROUTES/A.json',screen)
                with self.assertRaises(ValueError):ir.formal_records(prior,out,[job],runtime)

    def test_real_source_case_bytes_will_be_copied_without_reencoding(self):
        from suite_io import sha
        import shutil
        with tempfile.TemporaryDirectory() as td:
            f=HERE/'risk_sources/GHO_M20_A/site.json';g=Path(td)/'site.json';shutil.copyfile(f,g)
            self.assertEqual(sha(f),sha(g))
            self.assertNotEqual(hashlib.sha256(json.dumps(json.loads(f.read_text()),indent=2).encode()).hexdigest(),sha(f))

    def test_native_adapter_uses_bound_route_and_rejects_source_change(self):
        from enum import IntEnum
        from suite_io import write,sha
        spec=importlib.util.spec_from_file_location('tested_public_route_adapter',HERE/'methods/public_route_adapter.py');adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
        class Option(IntEnum):LANEFOLLOW=4
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);source=folder/'native.py';source.write_text('pinned source')
            native=types.ModuleType('leaderboard.utils.route_manipulation');native.__file__=str(source);native.interpolate_trajectory=lambda *a,**k:'ORIGINAL'
            utils=types.ModuleType('leaderboard.utils');utils.route_manipulation=native
            planner=types.ModuleType('agents.navigation.local_planner');planner.RoadOption=Option
            carla=types.SimpleNamespace(Location=lambda **k:types.SimpleNamespace(**k),Rotation=lambda **k:types.SimpleNamespace(**k),Transform=lambda loc,rot:types.SimpleNamespace(location=loc,rotation=rot))
            text='fixed map';screen=dict(accepted=True,source_sha256=sha(source),map_sha256=hashlib.sha256(text.encode()).hexdigest(),route_origin='TEST_ONLY',sparse_endpoints=[dict(x=0.,y=0.),dict(x=1.,y=0.)],route=[dict(x=i,y=0.,z=0.,yaw=0.,command=4) for i in [0.,1.]],gps_route=[dict(lat=0.,lon=i,command=4) for i in [0.,1.]])
            path=folder/'navigation_route.json';write(path,screen)
            mods={'carla':carla,'agents':types.ModuleType('agents'),'agents.navigation':types.ModuleType('agents.navigation'),'agents.navigation.local_planner':planner,'leaderboard':types.ModuleType('leaderboard'),'leaderboard.utils':utils}
            with mock.patch.dict(sys.modules,mods),mock.patch.dict('os.environ',dict(TRUSTRISK_NAV_ROUTE=str(path))):
                adapter.install()
                world=types.SimpleNamespace(get_map=lambda:types.SimpleNamespace(to_opendrive=lambda:text))
                gps,route=native.interpolate_trajectory(world,[carla.Location(x=0.,y=0.),carla.Location(x=1.,y=0.)])
                self.assertEqual([t.location.x for t,c in route],[0.,1.]);self.assertEqual(len(gps),2)
                self.assertEqual(native.interpolate_trajectory(world,[carla.Location(x=20.,y=0.),carla.Location(x=21.,y=0.)]),'ORIGINAL')
                source.write_text('changed source')
                with self.assertRaises(RuntimeError):adapter.install()

if __name__=='__main__':unittest.main()
