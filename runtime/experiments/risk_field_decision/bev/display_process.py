"""A private SDL display for the V2X agent, which selects SDL's dummy driver."""
import multiprocessing
import os

import carla
from .monitor import Monitor, capture


def display(connection,port):
    # This child owns SDL. The agent process keeps its original video driver.
    os.environ.pop('SDL_VIDEODRIVER',None)
    monitor = None
    try:
        client = carla.Client('127.0.0.1',port)
        client.set_timeout(30)
        monitor = Monitor(client.get_world())
        connection.send(True)
        while True:
            packet = connection.recv()
            if packet is None:
                break
            monitor.draw(*packet)
            connection.send(not monitor.closed)
            if monitor.closed:
                break
    except EOFError:
        pass
    finally:
        if monitor:
            monitor.close()
        connection.close()


class DisplayProcess:
    def __init__(self,world):
        self.world = world
        self.closed = False
        ctx = multiprocessing.get_context('spawn')
        self.pipe,child = ctx.Pipe()
        self.process = ctx.Process(target=display,args=(child,int(os.environ['PORT'])),daemon=True)
        self.process.start()
        child.close()
        try:
            self.pipe.recv()
        except EOFError as error:
            self.close()
            raise RuntimeError('BEV window could not initialize') from error

    def render(self,snapshot,ego_id,plan=(),key_ids=(),risk=None,status=None):
        state = capture(self.world,snapshot,ego_id)
        if state is None or self.closed:
            return
        try:
            self.pipe.send((state,plan,key_ids,risk,status))
            if not self.pipe.recv():
                self.close()
        except (EOFError,BrokenPipeError,ConnectionResetError):
            self.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.process.is_alive():
                self.pipe.send(None)
        except (BrokenPipeError,ConnectionResetError):
            pass
        self.pipe.close()
        self.process.join(2)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
