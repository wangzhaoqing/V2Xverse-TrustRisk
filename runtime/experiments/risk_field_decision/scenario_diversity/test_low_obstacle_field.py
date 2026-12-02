import unittest
import numpy as np
from low_obstacle_field import clusters, ground_plane

class TestLowOccupancy(unittest.TestCase):
    def setUp(self):
        xx, yy = np.meshgrid(np.arange(-4,18,.4), np.arange(-5,5,.4))
        self.ground = np.column_stack((xx.ravel(), yy.ravel(), (.025*xx-.01*yy-.1).ravel()))

    def test_slope_and_self_are_clear(self):
        roof=np.array([[1.,.5,.2],[1.1,.5,.25],[1.2,.6,.3]])
        self.assertEqual(clusters(np.vstack([self.ground,roof]),[2.,1.]), [])

    def test_debris_off_detector(self):
        debris=np.array([[6.,2.,.32],[6.2,2.2,.33],[6.5,2.1,.31],[6.3,2.15,.36]])
        boxes=clusters(np.vstack([self.ground,debris]),[2.,1.])
        self.assertEqual(len(boxes),1)
        center, extent, count=boxes[0]
        self.assertEqual(count,4)
        self.assertTrue((abs(debris[:,:2]-center)<=extent).all())

    def test_sparse_no_ground(self):
        self.assertIsNone(ground_plane(np.zeros((5,3))))

    def test_snapshot_independent_and_skips_stale_rsu(self):
        from low_obstacle_field import snapshot
        xyz = np.array([[3., 2., -1., .7]])
        ego = {'lidar': xyz}
        rsu = {'lidar': xyz, 'measurements': {'lidar_pose_'+k: i for i,k in enumerate('xyz')}}
        e, r, position = snapshot(ego, rsu, [0.])
        xyz[:, 1:3] += 4.
        np.testing.assert_equal(e, [[3.,2.,-1.]])
        np.testing.assert_equal(r, e)
        np.testing.assert_equal(position, [0.,1.,2.])
        self.assertIsNone(snapshot(ego, rsu, [.05])[1])
        self.assertIsNone(snapshot(ego, None, [None])[1])

    def test_same_physical_returns_from_both_sensors_match_planner_frame(self):
        import carla
        import math
        from types import SimpleNamespace as NS
        from low_obstacle_field import transform_cloud, add_observations, snapshot
        debris = np.array([[6.,2.,.32],[6.2,2.2,.33],[6.5,2.1,.31],[6.3,2.15,.36]])
        cloud = np.concatenate([self.ground, debris])
        pose = carla.Transform(carla.Location(x=80., y=10., z=5.),
                               carla.Rotation(yaw=77., pitch=13., roll=-9.))
        mount = carla.Transform(carla.Location(x=1.3,z=1.85),carla.Rotation(yaw=-90.))
        rsu = carla.Transform(carla.Location(x=86.,y=14.,z=12.),carla.Rotation(yaw=-90.))
        body = carla.BoundingBox(carla.Location(z=1.),carla.Vector3D(2.,1.,1.))
        field_yaw = math.radians(76.)
        streams = NS(origin=np.array([80.1,9.8]), yaw=field_yaw)
        world = transform_cloud(cloud, np.asarray(pose.get_matrix()))
        ego = {'lidar': transform_cloud(cloud, np.asarray(mount.get_inverse_matrix()))}
        road = {'lidar': transform_cloud(world, np.asarray(rsu.get_inverse_matrix())),
                'measurements': {'lidar_pose_'+axis: getattr(rsu.location,axis) for axis in 'xyz'}}
        agent = NS(lidar_pose=mount, rsu=[NS(lidar_pose=rsu)])
        actor = NS(get_transform=lambda: pose, bounding_box=body)
        for sources in ((ego,None,[]),(ego,road,[0.]),({'lidar':np.empty((0,4))},road,[0.])):
            field = NS(tracks=[], dt=.2)
            audit = add_observations(field,agent,snapshot(*sources),actor,streams)
            self.assertEqual(audit['clusters'],1)
            track = field.tracks[0]
            n = 8 if sources[1] is not None and len(sources[0]['lidar']) else 4
            self.assertEqual(track['return_count'],n)
            right = np.array([-math.sin(field_yaw),math.cos(field_yaw)])
            forward = np.array([math.cos(field_yaw),math.sin(field_yaw)])
            target = (world[-4:,:2]-streams.origin) @ np.array([right,forward]).T
            low, high = target.min(axis=0),target.max(axis=0)
            np.testing.assert_allclose(track['xy'][0], (high+low)*.5, atol=1e-5)
            np.testing.assert_allclose(track['extent'], ((high-low)*.5)[::-1]+.18, atol=1e-5)

    def test_additional_hypotheses_have_a_ground_status(self):
        points = np.array([[np.nan,0.,0.],[4.,2.,.2],[3.,1.,np.inf]])
        audit = {}
        self.assertEqual(clusters(points,[2.,1.],audit=audit),[])
        self.assertEqual(audit['status'],'ground_unresolved')
