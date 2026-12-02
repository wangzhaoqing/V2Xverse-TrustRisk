"""Deterministic geometry/metamorphic stress tests, NOT CARLA scene trials."""
from dataclasses import replace
import unittest

import numpy as np

from risk_field import RiskCloud, Upload, LocalField
from test_decision import path


class SweepTests(unittest.TestCase):
    def test_world_frame_equivariance_128_encounters(self):
        rng=np.random.RandomState(9021)
        for _ in range(128):
            angle=float(rng.uniform(-np.pi,np.pi));shift=rng.uniform(-300,300,2)
            rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
            objects=[]
            for i in range(4):
                objects.append(Upload('ego' if i%2==0 else 'rsu',i,[0,1,3,0][i],
                    10.-float(rng.choice([0.,.2,.4])),0.,tuple(rng.uniform(-12,12,2)),
                    tuple(rng.uniform(-4,4,2)),float(rng.uniform(.3,1.)),
                    (float(rng.uniform(1,3)),.6,float(rng.uniform(-np.pi,np.pi))),5))
            transformed=[replace(o,xy=tuple(rotation.dot(o.xy)+shift),
                velocity=tuple(rotation.dot(o.velocity)),box=(*o.box[:2],o.box[2]+angle)) for o in objects]
            paths=[path(v).waypoints for v in (0.,.8,5.)]
            a=RiskCloud(objects).for_ego(10.,np.zeros(2),0.,paths,2.,12.)
            b=RiskCloud(transformed).for_ego(10.,shift,angle,paths,2.,12.)
            for speed in (0.,.8,5.):
                np.testing.assert_allclose(a.evaluate(path(speed),.2,(2.45,1.)),
                                           b.evaluate(path(speed),.2,(2.45,1.)),rtol=1e-9,atol=1e-9)

    def test_larger_footprints_never_hide_risk_256_encounters(self):
        rng=np.random.RandomState(9022)
        for i in range(256):
            c=path(float(rng.uniform(0.,8.)))
            c.waypoints[:,0]=rng.uniform(-.08,.08)*c.waypoints[:,1]**2
            c.execution_bounds=(c.waypoints*.8,c.waypoints*1.2)
            u=Upload('ego',1,[0,1,3][i%3],9.6,0.,tuple(rng.uniform(-15,15,2)),
                     tuple(rng.uniform(-4,4,2)),.8,(2.,.6,float(rng.uniform(-np.pi,np.pi))),4)
            field=RiskCloud([u]).for_ego(10.,np.zeros(2),0.,[c.waypoints,*c.execution_bounds],2.,15.)
            small=field.evaluate(c,.2,(2.,.8))
            large=field.evaluate(c,.2,(2.8,1.2))
            self.assertTrue(all(b>=a-1e-12 for a,b in zip(small,large)))
            self.assertEqual(LocalField(field.modes+field.modes).evaluate(c,.2,(2.,.8)),small)


if __name__=='__main__':unittest.main()
