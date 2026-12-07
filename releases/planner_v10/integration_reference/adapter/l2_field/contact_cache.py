"""Candidate-local caching of target-independent contact geometry.

No candidate pruning, tolerances, interval budgets or numerical operations
are changed. Model lifetime is one continuous_contact call.
"""
import inspect
import textwrap


def install(module):
    source=textwrap.dedent(inspect.getsource(module._interval_gap))
    first=source.index('    middle=.5*(start+end)')
    last=source.index("    first=_at(target['xy']",first)
    calculation=source[first:last]
    cached=("    cache=model.setdefault('_interval_enclosure_cache',{})\n"
        "    key=(start,end)\n"
        "    if key not in cache:\n"+
        textwrap.indent(calculation,'    ')+
        "        cache[key]=(heading,forward,right,positions,half_length,half_width)\n"
        "    heading,forward,right,positions,half_length,half_width=cache[key]\n")
    source=source[:first]+cached+source[last:]
    namespace=dict(module._interval_gap.__globals__)
    exec(compile(source,'<candidate_local_contact_enclosure_cache>','exec'),namespace)
    module._interval_gap=namespace['_interval_gap']
    # continuous_contact retains its original function and globals.
    module.continuous_contact.__globals__['_interval_gap']=module._interval_gap
