"""Optional observer for a FUTURE dedicated run. Not installed by this package."""
import functools,math,time

def observe_step(original,sink,context,budget_ms=None,clock=None,synchronize=None):
    if budget_ms is not None and (not isinstance(budget_ms,(int,float)) or not math.isfinite(budget_ms) or budget_ms<=0):raise ValueError('Explicit positive wall-clock budget required')
    clock=clock or time.perf_counter
    @functools.wraps(original)
    def wrapped(*args,**kwargs):
        try:
            before=dict(context())
            if synchronize is not None:synchronize()
            start=clock()
        except Exception as exc:
            wrapped.observer_errors.append(repr(exc));return original(*args,**kwargs)
        status='RETURNED'
        try:return original(*args,**kwargs)
        except BaseException:
            status='RAISED';raise
        finally:
            # Timing/sink failures cannot replace policy exceptions or a returned object.
            try:
                if synchronize is not None:synchronize()
                duration=(clock()-start)*1000.
                sink(dict(version='TR_DECISION_TIMING_V1',context=before,status=status,wall_ms=duration,budget_ms=budget_ms,
                    deadline_missed=None if budget_ms is None else duration>budget_ms,
                    synchronization='EXPLICIT_CALLBACK' if synchronize is not None else 'HOST_WALL_NO_ACCELERATOR_COMPLETION_GUARANTEE',
                    scope='Wrapped decision call only; excludes perception, logging sink and actuator/network latency'))
            except Exception as exc:wrapped.observer_errors.append(repr(exc))
    wrapped.observer_errors=[]
    return wrapped

def summarize(records):
    valid=[r for r in records if r.get('version')=='TR_DECISION_TIMING_V1' and r.get('status')=='RETURNED' and isinstance(r.get('wall_ms'),(int,float)) and math.isfinite(r['wall_ms']) and r['wall_ms']>=0]
    if not valid:return dict(status='NOT_MEASURED',samples=0,p95_ms=None,deadline_miss_rate=None)
    def q(p):
        a=sorted(r['wall_ms'] for r in valid);x=(len(a)-1)*p;i=int(x);return a[i]*(1-x+i)+a[min(i+1,len(a)-1)]*(x-i)
    budgets={r.get('budget_ms') for r in valid};sync={r.get('synchronization') for r in valid}
    if len(budgets)!=1 or len(sync)!=1:raise ValueError('Mixed timing budgets/synchronization must be reported separately')
    return dict(status='OBSERVED_WALL_CLOCK',samples=len(valid),failed_calls=sum(r.get('status')=='RAISED' for r in records),p50_ms=q(.5),p95_ms=q(.95),p99_ms=q(.99),
        budget_ms=next(iter(budgets)),deadline_miss_rate=None if None in budgets else sum(r['deadline_missed'] for r in valid)/len(valid),synchronization=next(iter(sync)))
