import hashlib
MAP_SHA='7edc53b0be840e177598da7a4ed9571146d7b2595ce280d154c90f92e8a48851'

class Session:
    def __init__(self,port):self.port=port;self.client=None;self.original=None
    def __enter__(self):
        import carla
        self.client=carla.Client('127.0.0.1',self.port);self.client.set_timeout(60.)
        self.assert_empty();self.original=self.client.get_world().get_settings()
        if self.original.synchronous_mode:raise RuntimeError('Existing synchronous tick owner')
        return self
    def assert_empty(self):
        if self.client.get_server_version()!='784d9b9f' or self.client.get_client_version()!=self.client.get_server_version():raise RuntimeError('CARLA version mismatch')
        world=self.client.get_world()
        if any(a.type_id.startswith(('vehicle.','walker.','sensor.','controller.')) for a in world.get_actors()):raise RuntimeError('World occupied; no unknown actor deletion')
        if hashlib.sha256(world.get_map().to_opendrive().encode()).hexdigest()!=MAP_SHA:raise RuntimeError('Town05 identity mismatch; no reload')
        return world
    def idle(self):
        world=self.assert_empty();settings=world.get_settings()
        settings.synchronous_mode=False;settings.fixed_delta_seconds=None;world.apply_settings(settings)
    def __exit__(self,*args):
        if self.original is not None:
            world=self.assert_empty();world.apply_settings(self.original)
            actual=world.get_settings()
            if actual.synchronous_mode!=self.original.synchronous_mode or actual.fixed_delta_seconds!=self.original.fixed_delta_seconds:raise RuntimeError('World settings restoration mismatch')
