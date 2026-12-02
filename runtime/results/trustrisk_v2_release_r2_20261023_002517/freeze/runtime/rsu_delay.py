import copy
import math

class DelayQueue:
    def __init__(self, delay):
        if not math.isfinite(delay) or delay < 0: raise ValueError('invalid delay')
        self.delay = delay
        self.pending = []
        self.latest = None
        self.last_time = None
        self.sequence = 0

    def step(self, now, payload, metadata):
        if not math.isfinite(now) or (self.last_time is not None and now < self.last_time):
            raise ValueError('nonmonotonic clock')
        self.last_time = now
        if payload:
            if len(payload) != len(metadata): raise ValueError('metadata mismatch')
            packet = dict(sequence=self.sequence, ingress=now, release=now+self.delay,
                          payload=copy.deepcopy(payload), metadata=copy.deepcopy(metadata))
            self.sequence += 1
            self.pending.append(packet)
        ready = [p for p in self.pending if p['release'] <= now+1e-8]
        self.pending = [p for p in self.pending if p['release'] > now+1e-8]
        if ready: self.latest = ready[-1]
        if self.latest is None:
            return [], dict(consume_time=now, state='WARMUP_NO_PACKET', configured_delay=self.delay)
        packet = self.latest
        return copy.deepcopy(packet['payload']), dict(
            state='DELIVERED', sequence=packet['sequence'], consume_time=now,
            ingress_time=packet['ingress'], scheduled_release_time=packet['release'],
            queue_age=now-packet['ingress'], configured_delay=self.delay,
            sensors=[dict(m, aoi_s=now-m['source_time']) for m in packet['metadata']],
            timestamp_scope='source time inferred from sensor frame and synchronous fixed dt; consumer clock domain')
