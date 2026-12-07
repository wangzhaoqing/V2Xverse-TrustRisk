"""The grade baseline equals actor_z exactly when all samples equal it."""
def stage(folder):
    path=folder/'l2_field/road_grade.py'
    source=path.read_text()
    anchor="            grade = LaneGrade(anchor,samples,loc.z-center[3],loc.z)"
    if source.count(anchor)!=1:
        raise ValueError('Unexpected grade construction')
    source=source.replace(anchor,anchor+"\n            if grade.flat:\n                grade = None")
    compile(source,str(path),'exec')
    path.write_text(source)
