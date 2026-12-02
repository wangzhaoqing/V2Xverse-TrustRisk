"""Profiler-only development observer; never use profiled timings as benchmark latency."""
import cProfile
import functools
import time

def profile_call(original,sink,context):
    @functools.wraps(original)
    def wrapped(*args,**kwargs):
        # Failure to initialize observation cannot prevent the original call.
        try:prof=cProfile.Profile();ctx=dict(context());start=time.perf_counter();prof.enable()
        except Exception as exc:
            wrapped.errors.append(repr(exc));return original(*args,**kwargs)
        status='RETURNED'
        try:return original(*args,**kwargs)
        except BaseException:status='RAISED';raise
        finally:
            try:
                prof.disable();elapsed=(time.perf_counter()-start)*1000.;entries=[]
                for entry in prof.getstats():
                    code=entry.code
                    if isinstance(code,str):filename='<builtin>';line=0;name=code
                    else:filename=code.co_filename;line=code.co_firstlineno;name=code.co_name
                    entries.append(dict(filename=filename,line=line,function=name,calls=entry.callcount,recursive_calls=entry.reccallcount,
                        self_ms=1000*entry.inlinetime,cumulative_ms=1000*entry.totaltime))
                sink(dict(version='TR_CALL_COST_PROFILE_V1',context=ctx,status=status,profiled_wall_ms=elapsed,entries=entries,
                    scope='cProfile current thread; overhead perturbs timing; cumulative entries overlap; excludes profile sink'))
            except Exception as exc:wrapped.errors.append(repr(exc))
    wrapped.errors=[]
    return wrapped
