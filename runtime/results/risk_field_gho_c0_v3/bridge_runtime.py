import json
import os
from rsu_delay import DelayQueue
from sensor_frames import current_frame
import native_visibility
import recovery_candidate
from common_input import filter_packets

def capture(unit, world, consumer_time):
    requested = world.get_snapshot().frame
    raw, discarded = current_frame(unit.sensor_interface, requested)
    key = 'rsu_{}_lidar'.format(unit.id)
    frame = int(raw[key][0])
    snap = world.get_snapshot()
    settings = world.get_settings()
    dt = settings.fixed_delta_seconds
    if not settings.synchronous_mode or dt is None or abs(dt-0.05)>1e-6:
        raise RuntimeError('RSU bridge requires synchronous 0.05 s world')
    if frame != requested or snap.frame != requested:
        raise RuntimeError('Invalid/stale RSU source frame')
    native_visibility.rsu(unit, raw)
    payload = unit.process(raw, is_train=True)
    if payload is None: raise RuntimeError('RSU processing failed')
    return payload, dict(source_frame=frame, consumer_world_frame=snap.frame,
                         source_id=int(unit.id), discarded_old_sensor_samples=discarded, capture_policy='exact_current_frame', source_time=consumer_time-(snap.frame-frame)*dt,
                         source_time_kind='frame_derived', world_source_time=snap.timestamp.elapsed_seconds-(snap.frame-frame)*dt)

def deliver(agent, now, data, metadata):
    if 'comm_latency' in agent.config['simulation']:
        raise RuntimeError('Remove legacy comm_latency to avoid double injection')
    if not hasattr(agent, '_tr_rsu_queue'):
        agent._tr_rsu_queue = DelayQueue(float(os.environ['TRUSTRISK_RSU_DELAY_S']))
    delivered, record = agent._tr_rsu_queue.step(now, data, metadata)
    record.update(send_time_kind='queue_ingress_not_network_measurement', receive_time_kind='application_dequeue_not_network_measurement', send_time=record.get('ingress_time'), receive_time=now if record['state']=='DELIVERED' else None, use_time=now, drop_injected=False, fallback='empty_RSU' if record['state']!='DELIVERED' else 'latest_eligible_packet', step=agent.step, layer='processed_rsu_raw_before_intermediate_fusion',
                  ego_delayed=False, method=os.environ['TRUSTRISK_METHOD_LABEL'])
    scene=agent._gho_scene
    elapsed=scene.last_row['elapsed']
    before=len(delivered)
    delivered,dropped=filter_packets(delivered,elapsed,scene.case.get('recovery_schedule',{}).get('drop_window_s'))
    used_metadata=record.get('sensors',[]) if delivered else []
    agent._recovery_input_expected=dict(step=agent.step,elapsed=elapsed,drop_active=dropped,captured_packets=len(data),eligible_packets_before_drop=before,delivered_packets=len(delivered),captured_source_frames=[m['source_frame'] for m in metadata],source_frames=[m['source_frame'] for m in used_metadata],source_ids=[m['source_id'] for m in used_metadata])
    if dropped:
        record.update(delivery_state_before_drop=record['state'],state='DROPPED_RSU',drop_injected=True,fallback='empty_RSU_no_cached_delivery',receive_time=None)
    record.update(elapsed=elapsed,captured_packet_count=len(data),eligible_packet_count_before_drop=before,delivered_packet_count=len(delivered))
    recovery_candidate.input_status(agent.step, bool(delivered) and record['state']=='DELIVERED', record)
    with open(os.environ['TRUSTRISK_RSU_TRACE'], 'a', encoding='utf8') as stream:
        stream.write(json.dumps(record, allow_nan=False)+'\n')
    return delivered

def completed(agent, now):
    with open(os.environ['TRUSTRISK_RSU_TRACE'], 'a', encoding='utf8') as stream:
        controls=[None if c is None else dict(throttle=float(c.throttle),brake=float(c.brake),steer=float(c.steer),reverse=bool(c.reverse)) for c in agent.infer.prev_control]
        record=dict(control_scope='METHOD_CONTROL; actual returned controls recorded in applied_control trace',state='INFERENCE_COMPLETED',step=agent.step,consume_time=now,
                    method=os.environ['TRUSTRISK_METHOD_LABEL'],controls=controls,
                    risk_levels=[int(v) for v in getattr(agent.infer,'last_trust_risk_level',[])],
                    risk_states=[str(v) for v in getattr(agent.infer,'last_trust_risk_state',[])])
        stream.write(json.dumps(record)+'\n')
