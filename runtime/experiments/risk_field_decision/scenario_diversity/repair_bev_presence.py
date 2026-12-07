"""Correct projected underground actors in existing combined videos, CPU only.

Recorder positions are joined to saved native HUD by a globally proven frame
offset. Only explicit far-below-road bodies with matching ID/XY are omitted.
The original camera YUV planes remain byte-for-byte identical in lossless H264.
Original decisions, risk layers, timing and evaluation evidence are untouched.
"""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import carla
import cv2
import numpy as np
import pygame

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from bev.recorder_positions import read_positions, align_to_scene, actor_xy_matches
from bev.monitor import Monitor
from bev.risk_layer import RiskLayer
from video_catalog import MANIFEST, METADATA, digest, atomic_json, write_index

FFMPEG = str(Path(sys.executable).parents[2]/'contfact/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2')
W, H, RGB_W = 2000, 720, 1280
FRAME_BYTES = W*H*3//2
LOADED_SOURCE_SHA256 = digest(Path(__file__))


def read_frame(stream):
    chunks = []; size = 0
    while size < FRAME_BYTES:
        value = stream.read(FRAME_BYTES-size)
        if not value:
            if not size:
                return None
            raise RuntimeError('Truncated decoded YUV frame')
        chunks.append(value); size += len(value)
    return bytearray(b''.join(chunks))


def planes(frame):
    a = np.frombuffer(frame, dtype=np.uint8)
    n = W*H; c = n//4
    return a[:n].reshape(H, W), a[n:n+c].reshape(H//2, W//2), a[n+c:].reshape(H//2, W//2)


def camera_hash_update(h, frame):
    y, u, v = planes(frame)
    for p, columns in ((y, RGB_W), (u, RGB_W//2), (v, RGB_W//2)):
        h.update(p[:, :columns].tobytes())


def repair(entry, evidence):
    folder = Path(entry['source_trial']); video = Path(entry['video'])
    original_hash = digest(video)
    if original_hash != entry['sha256']:
        raise RuntimeError('Canonical video changed before repair')
    rows = {r['frame']: r for r in (json.loads(line) for line in (folder/'decision_hud.jsonl').open()) if r.get('scene')}
    receipt = json.loads((folder/'video_receipt.json').read_text())
    first = int(receipt['first_paired_frame']); last = int(receipt['last_paired_frame'])
    selected = {f: rows[f] for f in range(first, last+1) if f in rows}
    gaps = sorted(set(range(first,last+1)).difference(selected))
    if gaps != sorted(receipt.get('inter_decision_world_frames', [])):
        raise RuntimeError('Unverified HUD/video inter-decision gap')
    if last-first+1 != int(receipt['frames']):
        raise RuntimeError('Video frame count/HUD coverage mismatch')
    recorder_files = list((folder/'carla_recording').glob('*.log'))
    if len(recorder_files) != 1:
        raise RuntimeError('Ambiguous native recorder')
    recording = read_positions(recorder_files[0])
    base = json.loads((folder/'recording_clock.json').read_text())['world_frame']
    alignment = align_to_scene(recording, selected, base)
    roadmap_path = folder/'Town05_geometry.xodr'
    roadmap = carla.Map(recording.header['map_name'], roadmap_path.read_text())
    for frame in gaps:
        before, after = rows.get(frame-1), rows.get(frame+1)
        if not before or not after or after['step'] != before['step']+1:
            raise RuntimeError('Inter-decision frame has no original native neighbors')
        record = recording.frames.get(frame-base-alignment['offset'])
        if record is None:
            raise RuntimeError('Inter-decision frame has no recorder evidence')
        for position in record.positions.values():
            wp = roadmap.get_waypoint(carla.Location(x=position[0],y=position[1],z=position[2]),
                                      project_to_road=True,lane_type=carla.LaneType.Any)
            if wp is not None and wp.transform.location.z-position[2] > 100.:
                raise RuntimeError('Cannot leave an underground actor on a decision-gap frame')
    hidden = {}; proof = []; unmatched = 0
    for f, row in selected.items():
        record = alignment['world_frames'][f]
        for body in row['scene'][6]:
            actor_id = int(body[0]); pose = record.positions.get(actor_id)
            if pose is None:
                continue
            # This broad prefilter is only a display repair for scene staging
            # hundreds of metres below the physical map, never a risk decision.
            wp = roadmap.get_waypoint(carla.Location(x=pose[0], y=pose[1], z=pose[2]),
                                      project_to_road=True, lane_type=carla.LaneType.Any)
            if wp is None or wp.transform.location.z-pose[2] <= 100.:
                continue
            if not actor_xy_matches(record, body):
                unmatched += 1
                continue
            hidden.setdefault(f, set()).add(actor_id)
            proof.append(dict(frame=f, actor=actor_id, z_m=pose[2],
                              map_surface_z_m=float(wp.transform.location.z),
                              xy_matched=True, recorder_id=record.recorder_id))
    result = dict(schema='BEV_UNDERGROUND_PROJECTION_REPAIR_V1', source_trial=str(folder),
                  original_video_sha256=original_hash, recorder_sha256=recording.sha256,
                  map_sha256=digest(roadmap_path), global_recorder_frame_offset=alignment['offset'],
                  alignment_candidates=alignment['candidate_residuals'],
                  hidden_body_frame_count=len(proof), affected_native_frames=len(hidden),
                  unmatched_hidden_silhouettes_left_unchanged=unmatched,
                  excluded=proof, evaluation_unchanged=True, risk_field_unchanged=True,
                  no_scene_safety_credit=True, inter_decision_frames_preserved=gaps,
                  inter_decision_gap_contains_underground_actor=False)
    if not hidden:
        result.update(status='NO_UNDERGROUND_PROJECTION_FOUND', video_unchanged=True)
        atomic_json(evidence, result)
        return result
    # Render old/new overlays in one shared map/field cache. Transfer only
    # pixels changed by removal of solid actor glyphs and their four-second
    # display trails. The original camera and all other BEV pixels are retained.
    sys.path.insert(0, str(folder))
    from repair_native_video import bind_trial_field
    result['field_renderer'] = bind_trial_field(folder)
    world = SimpleNamespace(get_map=lambda: roadmap, get_actors=lambda: [])
    old = Monitor(world)
    old.display = old.display.copy()
    new = copy.copy(old)
    new.display = old.display.copy(); new.tile = old.tile.copy(); new.tracks = {}; new.last_frame = None
    # Same field cache; a second draw never recomputes the risk grid.
    new.risk_layer = old.risk_layer
    temporary = evidence.with_suffix('.repairing.mp4')
    decoder = subprocess.Popen([FFMPEG, '-v', 'error', '-nostdin', '-threads', '2', '-i', str(video),
                                '-f', 'rawvideo', '-pix_fmt', 'yuv420p', 'pipe:1'], stdout=subprocess.PIPE)
    encoder = subprocess.Popen([FFMPEG, '-v', 'error', '-nostdin', '-y', '-f', 'rawvideo',
                                '-pix_fmt', 'yuv420p', '-s', '2000x720', '-r', '20', '-i', 'pipe:0',
                                '-an', '-c:v', 'libx264', '-crf', '0', '-preset', 'veryfast', '-threads', '2',
                                '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary)], stdin=subprocess.PIPE)
    camera_digest = hashlib.sha256(); changed = 0; pixels = 0
    dirty_end = min(last, max(hidden)+81)
    start = time.monotonic()
    try:
        for f in range(first, last+1):
            raw = read_frame(decoder.stdout)
            if raw is None:
                raise RuntimeError('Original video ended before native terminal')
            camera_hash_update(camera_digest, raw)
            if f <= dirty_end and f in selected:
                row = copy.deepcopy(selected[f]); row.pop('scene_presence', None)
                if f >= last-19:
                    outcome = json.loads((folder/'result.json').read_text())
                    row.update(ending_status=outcome.get('native_status', 'UNKNOWN'),
                               interaction_complete=outcome.get('safe_complete_interaction', False))
                state = row['scene']; filtered = list(state)
                filtered[6] = [body for body in state[6] if int(body[0]) not in hidden.get(f, set())]
                old.draw(state, row.get('plan', []), [], risk=row.get('risk'), status=row)
                before = pygame.surfarray.array3d(old.display).transpose(1, 0, 2).copy()
                new.draw(filtered, row.get('plan', []), [], risk=row.get('risk'), status=row)
                after = pygame.surfarray.array3d(new.display).transpose(1, 0, 2).copy()
                mask = (np.any(before != after, axis=2)).astype(np.uint8)
                if mask.any():
                    mask = cv2.resize(mask, (720,720), interpolation=cv2.INTER_NEAREST)
                    mask = cv2.dilate(mask, np.ones((5,5), np.uint8)) > 0
                    bgr = cv2.resize(after[:,:,::-1], (720,720), interpolation=cv2.INTER_CUBIC)
                    replacement = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).ravel()
                    ry = replacement[:720*720].reshape(720,720)
                    ru = replacement[720*720:720*720*5//4].reshape(360,360)
                    rv = replacement[720*720*5//4:].reshape(360,360)
                    y,u,v = planes(raw)
                    y[:,RGB_W:][mask] = ry[mask]
                    # Every2x2 luma block touched by the repair owns its
                    # shared chroma texel; integer INTER_AREA can round a
                    # quarter-covered block to zero.
                    chroma = mask.reshape(360,2,360,2).any(axis=(1,3))
                    u[:,RGB_W//2:][chroma] = ru[chroma]
                    v[:,RGB_W//2:][chroma] = rv[chroma]
                    changed += 1; pixels += int(mask.sum())
            encoder.stdin.write(raw)
            if (f-first)%100 == 0:
                atomic_json(evidence.with_suffix('.progress.json'), dict(frame=f, last_frame=last,
                            changed_frames=changed, wall_s=time.monotonic()-start))
        if read_frame(decoder.stdout) is not None or decoder.wait(timeout=30) != 0:
            raise RuntimeError('Original video has unexpected additional frames or decode error')
        encoder.stdin.close()
        if encoder.wait(timeout=30) != 0:
            raise RuntimeError('Lossless H264 encoder failed')
        verifier = subprocess.Popen([FFMPEG, '-v', 'error', '-xerror', '-nostdin', '-threads', '2',
                                     '-i', str(temporary), '-f', 'rawvideo', '-pix_fmt', 'yuv420p', 'pipe:1'], stdout=subprocess.PIPE)
        verified = hashlib.sha256(); count = 0
        while True:
            raw = read_frame(verifier.stdout)
            if raw is None: break
            camera_hash_update(verified, raw); count += 1
        if verifier.wait(timeout=30) != 0 or count != last-first+1 or verified.hexdigest() != camera_digest.hexdigest():
            raise RuntimeError('Original CARLA camera decoded pixels or frame coverage changed')
        result.update(status='REPAIRED_AND_CAMERA_PIXEL_IDENTICAL', frames=count, changed_bev_frames=changed,
                      changed_bev_pixels=pixels, camera_yuv420_sha256=verified.hexdigest(),
                      camera_pixels_preserved=True, codec='H264 lossless YUV420p',
                      video_sha256=digest(temporary), wall_seconds=time.monotonic()-start,
                      source_code_sha256=LOADED_SOURCE_SHA256)
        atomic_json(evidence, result)
        with (METADATA/'catalog.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            manifest = json.loads(MANIFEST.read_text()); key = entry['case']+'/'+entry['method']
            current = manifest['entries'][key]
            if current['sha256'] != original_hash or digest(video) != original_hash:
                raise RuntimeError('Canonical video was replaced by a newer native result')
            with (METADATA/'publication_history.jsonl').open('a') as out:
                out.write(json.dumps(dict(operation='BEV_UNDERGROUND_PROJECTION_REPAIR', previous=current,
                                          repair_receipt=str(evidence), new_sha256=result['video_sha256']))+'\n')
            temporary.replace(video)
            current.update(sha256=result['video_sha256'], size_bytes=video.stat().st_size,
                           mtime_ns=video.stat().st_mtime_ns,
                           display_repair=dict(receipt=str(evidence), sha256=digest(evidence),
                                               camera_pixels_preserved=True))
            atomic_json(MANIFEST, manifest); write_index(manifest)
        return result
    finally:
        for process in (decoder, encoder):
            if process.poll() is None:
                process.terminate()
        old.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--key', required=True)
    parser.add_argument('--evidence-dir', type=Path, required=True)
    args = parser.parse_args(); args.evidence_dir.mkdir(parents=True, exist_ok=True)
    entry = json.loads(MANIFEST.read_text())['entries'][args.key]
    evidence = args.evidence_dir/(args.key.replace('/', '_')+'.json')
    result = repair(entry, evidence)
    print(json.dumps({k: result.get(k) for k in ('status','frames','hidden_body_frame_count','changed_bev_frames','camera_pixels_preserved','wall_seconds')}))


if __name__ == '__main__':
    os.environ.setdefault('SDL_VIDEODRIVER','dummy')
    os.environ.setdefault('SDL_AUDIODRIVER','dummy')
    main()
