"""Model-independent shadow validation. Never imports a driving/controller API."""
import bisect,math

def finite(x):return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)
def require(x,message):
    if not x:raise ValueError(message)

def validate(packet,use_time,use_clock_id='carla_sim_seconds'):
    require(packet.get('version')=='TR_PREDICTION_PACKET_V1','Unknown packet version')
    require(packet.get('coordinate_frame')=='carla_world_xy_m','World CARLA xy in metres required')
    require(packet.get('actor_class') in ['PEDESTRIAN','BICYCLE','MOTOR_VEHICLE','UNKNOWN'],'Actor class must be explicit')
    require(isinstance(packet.get('target_id'),(str,int)) and not isinstance(packet.get('target_id'),bool) and str(packet['target_id'])!='','Target identity missing')
    for n in ['model_id','config_hash','source','clock_id']:
        require(isinstance(packet.get(n),str) and bool(packet[n]),'Missing provenance: '+n)
    require(len(packet['config_hash'])==64 and all(c in '0123456789abcdef' for c in packet['config_hash']),'config_hash must be an actual SHA256 encoding')
    require(isinstance(packet.get('reference_frame'),int) and not isinstance(packet['reference_frame'],bool) and packet['reference_frame']>=0,'Explicit nonnegative prediction reference frame required')
    require(packet['clock_id']==use_clock_id,'Source/use clocks must be explicitly aligned')
    require(not any(k in packet for k in ['gt','ground_truth','future_gt_world_xy','future_labels']),'Future GT is forbidden in the provider contract')
    times=[packet.get(n) for n in ['observed_at','reference_time','issued_at','received_at']]+[use_time]
    require(all(finite(x) for x in times),'Nonfinite/missing clock')
    require(all(a<=b+1e-6 for a,b in zip(times,times[1:])),'Noncausal observed/reference/issued/received/use times')
    state=packet.get('status');require(state in ['VALID','UNAVAILABLE'],'Explicit VALID/UNAVAILABLE status required')
    if state=='UNAVAILABLE':
        require(bool(packet.get('failure_reason')),'Unavailable packet needs a reason')
        return dict(status='UNAVAILABLE_UNKNOWN',source_aoi_s=use_time-times[0],prediction_age_s=use_time-times[1],deployable=False)
    ft=packet.get('future_timestamps',[]);modes=packet.get('trajectories_world_xy',[]);weights=packet.get('mode_weights',[]);mask=packet.get('valid_mask',[]);ext=packet.get('extrapolated_mask',[])
    require(len(ft)==50 and all(finite(x) for x in ft),'Expected50 absolute future timestamps')
    require(all(abs(t-(times[1]+.1*(i+1)))<1e-5 for i,t in enumerate(ft)),'H30/F50 future grid must be reference+.1...+5s')
    require(len(modes)==len(weights)==len(mask)==len(ext)==6,'Exactly6 modes, weights and masks required')
    require(all(finite(w) and w>=0 for w in weights) and abs(sum(weights)-1)<1e-5,'Invalid mode weight distribution')
    for k in range(6):
        require(len(modes[k])==len(mask[k])==len(ext[k])==50,'Mode/mask length mismatch')
        require(all(isinstance(v,bool) for v in mask[k]+ext[k]),'Masks must be booleans')
        require(all(len(x)==2 and all(finite(v) for v in x) for x in modes[k]),'Invalid trajectory coordinates')
        require(all(not e or v for e,v in zip(ext[k],mask[k])),'Extrapolated sample cannot be invalid')
    observed=packet.get('history_observed_mask',[]);imputed=packet.get('history_imputed_mask',[])
    require(len(observed)==len(imputed)==30 and all(isinstance(x,bool) for x in observed+imputed),'Original observed/imputed history masks required')
    require(all(not(a and b) for a,b in zip(observed,imputed)),'Imputation must not be relabeled a real observation')
    unc=packet.get('uncertainty')
    if unc is not None:
        require(unc.get('kind')=='isotropic_position_std_m' and bool(unc.get('calibration_id')),'Uncertainty requires defined semantics/provenance')
        values=unc.get('values',[]);require(len(values)==6 and all(len(v)==50 and all(finite(x) and x>=0 for x in v) for v in values),'Uncertainty shape/values invalid')
    return dict(status='VALID_FOR_SHADOW_ONLY',source_aoi_s=use_time-times[0],prediction_age_s=use_time-times[1],deployable=False,
        sigma_available=unc is not None,mode_weights_are_collision_probabilities=False)

def world_to_local(point,pose):
    # Matches frozen TrustRisk geometry.world_to_local: [right,forward].
    a=math.radians(pose['yaw']);dx=point[0]-pose['x'];dy=point[1]-pose['y']
    return [-math.sin(a)*dx+math.cos(a)*dy,math.cos(a)*dx+math.sin(a)*dy]

def prepare_shadow(packet,use_time,pose,consumer_dt=.2,consumer_steps=10,use_clock_id='carla_sim_seconds'):
    report=validate(packet,use_time,use_clock_id)
    require(finite(consumer_dt) and consumer_dt>0 and isinstance(consumer_steps,int) and not isinstance(consumer_steps,bool) and consumer_steps>0,'Invalid consumer grid')
    require(all(finite(pose.get(n)) for n in ['x','y','yaw']),'Finite consumption-time ego pose required')
    result=dict(report,target_id=packet['target_id'],actor_class=packet['actor_class'],future_times=[use_time+consumer_dt*(i+1) for i in range(consumer_steps)],
        all_modes_world=[],all_modes_right_forward=[],valid_mask=[],extrapolated_mask=[],sigma=None,
        runtime_installed=False,controls_written=False,legacy_consumer_ready=False)
    if packet['status']=='UNAVAILABLE':return result
    times=packet['future_timestamps'];sigma=[]
    for k,path in enumerate(packet['trajectories_world_xy']):
        points=[];valid=[];extrap=[];sig=[]
        for t in result['future_times']:
            j=bisect.bisect_left(times,t);exact=j<len(times) and abs(times[j]-t)<1e-6
            if exact:lo=hi=j
            elif j==0 or j==len(times):lo=hi=None
            else:lo,hi=j-1,j
            ok=lo is not None and packet['valid_mask'][k][lo] and packet['valid_mask'][k][hi]
            if not ok:points.append(None);valid.append(False);extrap.append(False);sig.append(None);continue
            w=0. if lo==hi else (t-times[lo])/(times[hi]-times[lo])
            points.append([path[lo][d]*(1-w)+path[hi][d]*w for d in [0,1]]);valid.append(True)
            extrap.append(packet['extrapolated_mask'][k][lo] or packet['extrapolated_mask'][k][hi])
            u=packet.get('uncertainty');sig.append(None if u is None else u['values'][k][lo]*(1-w)+u['values'][k][hi]*w)
        result['all_modes_world'].append(points);result['all_modes_right_forward'].append([None if p is None else world_to_local(p,pose) for p in points]);result['valid_mask'].append(valid);result['extrapolated_mask'].append(extrap);sigma.append(sig)
    result['mode_weights']=list(packet['mode_weights']);result['sigma']=sigma if packet.get('uncertainty') is not None else None
    result['requested_horizon_s']=consumer_dt*consumer_steps;result['provider_remaining_horizon_s']=max(0.,times[-1]-use_time)
    result['status']='EXPIRED_OR_INVALID_UNKNOWN' if not any(any(m) for m in result['valid_mask']) else 'VALID_FOR_SHADOW_ONLY'
    result['remaining_integration_tasks']=['Explicit multimode risk aggregation','Calibrated confidence/sigma semantics','Consumer and action horizon audit','Failover and target lifecycle validation']
    return result
