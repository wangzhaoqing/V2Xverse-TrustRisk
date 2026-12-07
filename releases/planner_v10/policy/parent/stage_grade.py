"""Install the grade-aware height check into one staged P26 trial only."""
from pathlib import Path
import shutil


def stage(folder):
    field = Path(folder)/'l2_field'
    sources = {}
    for name in ('driving_surface','execution_prefix','route_corridor'):
        path = field/(name+'.py')
        sources[name] = path.read_text()
    def replace(name,before,after):
        if sources[name].count(before)!=1:
            raise ValueError('Staged '+name+' lacks expected anchor '+before)
        sources[name] = sources[name].replace(before,after)
    replace('driving_surface','class _RawCounter:', 'from .road_grade import build_grade\n\n\nclass _RawCounter:')
    replace('driving_surface','    key=(float(point[0]),float(point[1]))', "    key=(float(point[0]),float(point[1]),z,getattr(counter,'grade',None))")
    replace('driving_surface','result=get((float(point[0]),float(point[1])))',"result=get((float(point[0]),float(point[1]),z,getattr(counter,'grade',None)))")
    replace('driving_surface',"result.update(z_error_m=abs(wz-z),waypoint=dict(",
            """grade = getattr(counter,'grade',None)
        expected = grade.checked_reference(wp,point,wz) if grade is not None else z
        result.update(z_reference_m=expected,z_error_m=abs(wz-expected),waypoint=dict(""")
    replace('driving_surface','        state=getattr(manager,', "        grade=build_grade(manager,road_map,transform)\n        key+=(grade,)\n        state=getattr(manager,")
    replace('execution_prefix',"    cached=getattr(manager,'_progressive_execution_prefix_road_cache',None)", "    grade=build_grade(manager,raw,actor.get_transform())\n    key+=(grade,)\n    cached=getattr(manager,'_progressive_execution_prefix_road_cache',None)")
    replace('driving_surface',"cache=state[1];counter=_RawCounter(road_map);resolver=map_class(manager,counter)",
        "cache=state[1];counter=_RawCounter(road_map);resolver=map_class(manager,counter)\n        counter.grade=grade")
    replace('execution_prefix','from .driving_surface import _lookup,_RawCounter',
            'from .driving_surface import _lookup,_RawCounter\nfrom .road_grade import build_grade')
    replace('execution_prefix','cache=cached[1];counter=_RawCounter(raw);resolver=cls(manager,counter)',
            'cache=cached[1];counter=_RawCounter(raw);resolver=cls(manager,counter)\n    counter.grade=grade')
    replace('route_corridor','for _, ids, _, _, heights, _ in road.intersections(points, self.allowed):\n                result[ids[np.abs(heights-z) <= MAX_HEIGHT_ERROR]] = True',
        '''for key, ids, stations, _, heights, _ in road.intersections(points, self.allowed):
                grade = getattr(self,'_grade',None)
                expected = grade.checked_array(key,stations,points[ids],heights) if grade is not None else z
                result[ids[np.abs(heights-expected) <= MAX_HEIGHT_ERROR]] = True''')
    replace('route_corridor','in road.intersections(point[None, :]) if abs(heights[0]-z) <= MAX_HEIGHT_ERROR]',
        '''in road.intersections(point[None, :]) if abs(heights[0]-
                                  (self._grade.checked_array(key, station, point[None,:],heights)[0] if getattr(self,'_grade',None) is not None else z)) <= MAX_HEIGHT_ERROR]''')
    replace('route_corridor','for key, _, _, _, heights, _\n                                  in road.intersections(point[None, :])',
        'for key, _, station, _, heights, _\n                                  in road.intersections(point[None, :])')
    replace('route_corridor','            if self._frame != frame:','''            from .road_grade import build_grade
            context = getattr(manager,'_road_validation_context',None)
            road_map = context[0] if context is not None else actor.get_world().get_map()
            self._grade = build_grade(manager,road_map,pose)
            frame += (self._grade,)
            if self._frame != frame:''')
    for name,source in sources.items():
        compile(source,str(field/(name+'.py')),'exec')
    shutil.copyfile(str(Path(__file__).with_name('road_grade.py')), str(field/'road_grade.py'))
    for name,source in sources.items():
        (field/(name+'.py')).write_text(source)
