"""Resolve overlapping connector lookup at each sample using fixed route proof."""
from pathlib import Path


def stage(folder):
    path=Path(folder)/'l2_field/junction_road.py'
    text=path.read_text()
    edits=[
        ("if i == 0 and direction < .25:","if direction < .25:"),
        ('junction_guard.resolve_origin(location, heading, wp)',
         'junction_guard.resolve_origin(location, heading, wp, i)'),
        ('self.origin_association=None','self.origin_association=None\n        self.sample_associations=[]'),
        ('def resolve_origin(self,location,heading,raw):','def resolve_origin(self,location,heading,raw,sample=0):'),
        ('waypoint,self.origin_association=match\n        return waypoint',
         '''waypoint,proof=match
        proof=dict(proof,sample=int(sample),contract='same_junction_published_sample_connector_v1')
        self.sample_associations.append(proof)
        if sample==0:self.origin_association=proof
        return waypoint'''),
        ("        f=center_wp.transform.get_forward_vector()\n",'''        location=self.manager._make_carla_location(float(center[0]),float(center[1]),float(self.pose.location.z))
        resolved=self.resolve_origin(location,heading,center_wp,-1)
        if resolved is not None:
            center_wp=resolved
            record['connector_association']=self.sample_associations[-1]
        f=center_wp.transform.get_forward_vector()
'''),
        ('reference_sha256=self.reference_sha256,body_checks=self.body_checks,',
         'reference_sha256=self.reference_sha256,sample_connector_associations=self.sample_associations,body_checks=self.body_checks,')]
    for old,new in edits:
        if text.count(old)!=1:raise ValueError('Unknown connector source anchor: '+old)
        text=text.replace(old,new)
    compile(text,str(path),'exec');path.write_text(text)
