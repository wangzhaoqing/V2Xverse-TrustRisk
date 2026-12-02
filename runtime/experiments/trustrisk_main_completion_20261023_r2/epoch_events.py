"""Retain all callbacks, partition by the last controlled terminal frame."""
def partition(events,terminal_frame,known_frames):
    if terminal_frame is None:
        return list(events),[],[e['frame'] for e in events if e['frame'] not in known_frames]
    primary=[e for e in events if e['frame']<=terminal_frame]
    after=[e for e in events if e['frame']>terminal_frame]
    return primary,after,[e['frame'] for e in primary if e['frame'] not in known_frames]
