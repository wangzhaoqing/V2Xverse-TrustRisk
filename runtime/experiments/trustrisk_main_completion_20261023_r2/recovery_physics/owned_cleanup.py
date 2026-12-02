"""Confirm destruction from a fresh server inventory, not destroy return values."""
def cleanup(world, actors):
    audit=[]
    for actor in actors:
        item={'id':actor.id}
        try:item['destroy_return']=repr(actor.destroy())
        except Exception as exc:item['destroy_exception']=repr(exc)
        audit.append(item)
    # A synchronous tick commits queued destruction before querying the server.
    try:
        world.tick()
        remaining={a.id for a in world.get_actors()}
    except Exception as exc:
        return audit,['Unable to verify owned actor removal: '+repr(exc)]
    errors=[]
    for item in audit:
        item['absent_after_tick']=item['id'] not in remaining
        if not item['absent_after_tick']:errors.append('Owned actor still present: '+str(item['id']))
    return audit,errors
