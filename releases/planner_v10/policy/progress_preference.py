"""Test forward solutions before a standstill when their soft cost is comparable.
No action bypasses the existing road and actual observed-body collision pass.
"""
def order(ranked, rows, speed):
    stationary=[x for x in ranked if rows[x[1]]['progress_m']<.25 and rows[x[1]]['speed']<.3]
    if speed>.5 or not stationary:return sorted(ranked,key=lambda x:(x[0],x[1]))
    best=min(x[0] for x in stationary)
    def key(x):
        row=rows[x[1]]
        progress=row['progress_m']>.5 and row['speed']>=.3
        return (0 if progress and x[0]<=best+1. else 1,x[0],x[1])
    return sorted(ranked,key=key)
