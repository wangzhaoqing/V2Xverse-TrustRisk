"""Engineering ego steering revision only. Target Follower stays unchanged."""
import math
from motion import Follower,sample

class EgoFollower(Follower):
 def __init__(self,path):
  super().__init__(path);self.rear_tracker=Follower(path);self.last_tracking={}
 def command(self,state,target_speed,force_brake=False):
  # Preserve longitudinal servo, original body-path progress and endpoint logic.
  control,progress,error,done=super().command(state,target_speed,force_brake)
  yaw=math.radians(state['yaw']);rear=dict(state,x=state['x']-1.4*math.cos(yaw),y=state['y']-1.4*math.sin(yaw))
  rear_s,rear_error=self.rear_tracker.locate(rear)
  lookahead=max(2.5,state['speed']*.6)
  look=sample(self.path,self.arc,rear_s+lookahead)
  dx=look['x']-rear['x'];dy=look['y']-rear['y'];lateral=-math.sin(yaw)*dx+math.cos(yaw)*dy
  steer=max(-1.,min(1.,math.atan2(2*2.8*lateral,max(dx*dx+dy*dy,.1))/math.radians(35)))
  old=control['steer'];control['steer']=steer
  self.last_tracking=dict(revision='rear_axle_pure_pursuit_r2',rear_s=rear_s,rear_error_m=rear_error,lookahead_m=lookahead,look=look,old_center_steer=old,new_rear_steer=steer,assumed_rear_offset_m=1.4,engineering_only=True)
  return control,progress,error,done
