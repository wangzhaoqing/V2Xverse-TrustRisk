"""Engineering reference only. No imports from tested method controllers."""
import math
from motion import Follower,sample

def speed_for_bend(path,arc,s,nominal=4.):
 # Slow before the turn, retain a low speed until the turn is behind the car.
 yaws=[sample(path,arc,s+d)['yaw'] for d in [-3,0,3,6,9]]
 bend=max(abs((a-b+180)%360-180) for a in yaws for b in yaws)
 return min(nominal,2.) if bend>8. else nominal

class ReferenceFollower(Follower):
 def command(self,state,target_speed,force_brake=False):
  s,error=self.locate(state);done=s>=self.arc[-1]-1.
  target_speed=speed_for_bend(self.path,self.arc,s,target_speed)
  target_speed=min(target_speed,math.sqrt(3.*max(0.,self.arc[-1]-s-.5)))
  self.effective_speed_command=target_speed
  look=sample(self.path,self.arc,s+max(1.5,state['speed']*.55))
  yaw=math.radians(state['yaw']);dx=look['x']-state['x'];dy=look['y']-state['y']
  lateral=-math.sin(yaw)*dx+math.cos(yaw)*dy
  steer=max(-1.,min(1.,math.atan2(2*2.8*lateral,max(dx*dx+dy*dy,.1))/math.radians(35)))
  throttle,brake=self.servo.update(target_speed,state['speed'],braking=force_brake or done)
  return dict(throttle=throttle,brake=brake,steer=steer),s,error,done
