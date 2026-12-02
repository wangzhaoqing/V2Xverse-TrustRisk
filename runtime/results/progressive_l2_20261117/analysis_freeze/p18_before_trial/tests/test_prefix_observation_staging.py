import hashlib
import importlib.util
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace as NS
import unittest

import carla

from run_cell import FREEZE,stage_prefix_observations


class PrefixObservationStagingTests(unittest.TestCase):
    def test_real_template_logs_same_snapshot_velocity_and_angular_units(self):
        template=FREEZE/'runtime/scene_geometry.py'
        before=hashlib.sha256(template.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'scene_geometry.py'
            shutil.copyfile(str(template),str(path))
            stage_prefix_observations(directory)
            spec=importlib.util.spec_from_file_location('prefix_test_scene_observer',str(path))
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            velocity=carla.Vector3D(x=.3,y=1.2,z=-.1)
            angular=carla.Vector3D(x=1.,y=-2.,z=12.)
            transform=carla.Transform(carla.Location(x=12.,y=-50.,z=.1),carla.Rotation(yaw=60.))
            actor=NS(id=9,type_id='vehicle.fixture',bounding_box=carla.BoundingBox(
                carla.Location(x=.004),carla.Vector3D(x=2.45,y=1.06,z=.75)))
            snapshot=NS(find=lambda identifier:NS(get_transform=lambda:transform,
                get_velocity=lambda:velocity,get_angular_velocity=lambda:angular))
            result=module.state(actor,snapshot)
            self.assertEqual(result['velocity_world'],dict(x=velocity.x,y=velocity.y,z=velocity.z))
            self.assertEqual(result['angular_velocity_degrees_per_s'],dict(x=1.,y=-2.,z=12.))
            self.assertEqual(result['vx'],result['velocity_world']['x'])
            self.assertEqual(result['vz'],result['velocity_world']['z'])
            self.assertEqual(result['transform']['yaw'],60.)
            with self.assertRaisesRegex(ValueError,'Incompatible staging template'):
                stage_prefix_observations(directory)
        self.assertEqual(hashlib.sha256(template.read_bytes()).hexdigest(),before)


if __name__=='__main__':unittest.main()
