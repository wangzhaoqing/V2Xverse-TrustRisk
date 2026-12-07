"""Verify published BEV presence repairs without changing videos/evaluation.

Default verification redecodes the current repaired H264 files on CPU and
recomputes every CARLA YUV plane hash plus exact decoded frame counts. The
original camera stream hash was computed by the repair process before editing;
publication history binds that original video and original evaluation hashes.
"""
import argparse
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
CATALOG = ROOT/'results/video_catalog/manifest.json'
AUDIT = ROOT/'results/decision_research_20261202/observation_coverage/video_underground_actor_audit.json'
REPAIRS = ROOT/'results/decision_research_20261202/video_presence_repair'
FFMPEG = str(Path(sys.executable).parents[2]/'contfact/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2')
WIDTH, HEIGHT, CAMERA_WIDTH = 2000, 720, 1280
FRAME_BYTES = WIDTH*HEIGHT*3//2


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024*1024), b''):
            result.update(data)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def resolve(path):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (ROOT/path).resolve()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_hash(path, expected, label):
    require(Path(path).is_file(), 'Missing '+label+': '+str(path))
    actual = digest(path)
    require(actual == expected, label+' hash mismatch')
    return actual


def decode_camera(path, executable=FFMPEG):
    """Return decoded frame count and same camera-plane hash as the repairer."""
    command = [executable, '-v', 'error', '-xerror', '-nostdin', '-threads', '2',
               '-i', str(path), '-f', 'rawvideo', '-pix_fmt', 'yuv420p', 'pipe:1']
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    result = hashlib.sha256(); count = 0
    try:
        while True:
            parts = []; size = 0
            while size < FRAME_BYTES:
                part = process.stdout.read(FRAME_BYTES-size)
                if not part:
                    break
                parts.append(part); size += len(part)
            if size == 0:
                break
            require(size == FRAME_BYTES, 'Truncated decoded camera frame')
            value = np.frombuffer(b''.join(parts), dtype=np.uint8)
            n = WIDTH*HEIGHT; c = n//4
            for plane, columns in ((value[:n].reshape(HEIGHT, WIDTH), CAMERA_WIDTH),
                                   (value[n:n+c].reshape(HEIGHT//2, WIDTH//2), CAMERA_WIDTH//2),
                                   (value[n+c:].reshape(HEIGHT//2, WIDTH//2), CAMERA_WIDTH//2)):
                result.update(plane[:, :columns].tobytes())
            count += 1
        error = process.stderr.read().decode('utf-8', errors='replace')
        require(process.wait(timeout=30) == 0, 'H264 decode error: '+error[-1000:])
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
        process.stdout.close()
        process.stderr.close()
    return dict(decoded_frames=count, camera_yuv420_sha256=result.hexdigest())


def verify_entry(key, entry, audit_row, history, recheck_pixels=True):
    folder = resolve(entry['source_trial']); video = resolve(entry['video'])
    require(key == entry['case']+'/'+entry['method'], 'Catalog key identity mismatch')
    check_hash(video, entry['sha256'], 'published video')
    stat = video.stat()
    require(stat.st_size == entry['size_bytes'] and stat.st_mtime_ns == entry['mtime_ns'],
            'Published video stat mismatch')
    for name in ('result.json', 'video_receipt.json', 'video_quality.json'):
        require(name in entry['evidence_sha256'], 'Catalog lacks original evidence binding: '+name)
        check_hash(folder/name, entry['evidence_sha256'][name], name)
    native_receipt = read(folder/'video_receipt.json')
    quality = read(folder/'video_quality.json')
    expected = native_receipt['last_paired_frame'] - native_receipt['first_paired_frame'] + 1
    require(native_receipt['frames'] == expected and native_receipt.get('coverage_verified') is True,
            'Original native video frame receipt incomplete')
    require(quality.get('decoded_frames') == expected and quality.get('expected_frames') == expected
            and quality.get('coverage_verified') is True and quality.get('passed') is True,
            'Original video quality frame binding incomplete')
    require(not native_receipt.get('black_frames') and not native_receipt.get('white_frames')
            and not quality.get('black_frames') and not quality.get('white_frames'),
            'Original quality contains black/white frames')
    result = dict(key=key, source_trial=str(folder), video=str(video),
                  video_sha256=entry['sha256'], expected_frames=expected,
                  original_evidence_sha256=dict(entry['evidence_sha256']))
    if not audit_row.get('hidden_xy_verified_actor_frames', 0):
        result.update(status='UNCHANGED_CATALOG_SLOT_HASH_VERIFIED', repaired=False)
        return result

    require('display_repair' in entry, 'Affected slot lacks display repair')
    display = entry['display_repair']; receipt_path = resolve(display['receipt'])
    check_hash(receipt_path, display['sha256'], 'display repair receipt')
    repair = read(receipt_path)
    require(repair.get('schema') == 'BEV_UNDERGROUND_PROJECTION_REPAIR_V1'
            and repair.get('status') == 'REPAIRED_AND_CAMERA_PIXEL_IDENTICAL',
            'Incomplete display repair status')
    require(resolve(repair['source_trial']) == folder and repair['video_sha256'] == entry['sha256'],
            'Display repair source/video mismatch')
    require(repair.get('camera_pixels_preserved') is True and display.get('camera_pixels_preserved') is True,
            'CARLA pixel identity not asserted')
    require(all(repair.get(k) is True for k in ('evaluation_unchanged','risk_field_unchanged','no_scene_safety_credit')),
            'Display repair lacks evaluation/field boundaries')
    require(repair.get('frames') == expected and repair.get('codec') == 'H264 lossless YUV420p',
            'Repaired frame/codec receipt mismatch')
    require(repair.get('hidden_body_frame_count') == audit_row['hidden_xy_verified_actor_frames'],
            'Repair excluded actor-frame count differs from audited input')
    exclusions = repair.get('excluded', [])
    require(len(exclusions) == repair['hidden_body_frame_count'] and len({(r['frame'],r['actor']) for r in exclusions}) == len(exclusions),
            'Excluded actor-frame receipt duplicates or missing rows')
    require(all(r.get('xy_matched') is True and r['map_surface_z_m']-r['z_m'] > 100. for r in exclusions),
            'Excluded actor lacks strict height/XY proof')
    require(repair.get('unmatched_hidden_silhouettes_left_unchanged') == 0,
            'Some audited hidden actors remain uncorrected')
    recorder = list((folder/'carla_recording').glob('*.log'))
    require(len(recorder) == 1, 'Ambiguous native recorder')
    check_hash(recorder[0], repair['recorder_sha256'], 'native recorder')
    require(repair['recorder_sha256'] == audit_row['recorder_sha256'], 'Recorder audit/repair mismatch')
    check_hash(folder/'Town05_geometry.xodr', repair['map_sha256'], 'public map')
    field = repair['field_renderer']
    require(resolve(field['source']) == folder/'l2_field/field.py', 'A different field renderer was used')
    check_hash(folder/'l2_field/field.py', field['sha256'], 'native field renderer')
    renderer_sources = [Path(__file__).with_name('repair_bev_presence.py')]
    renderer_sources.extend((REPAIRS/'source_snapshots').glob('*.py'))
    available_sources = {digest(p):str(p.resolve()) for p in renderer_sources if p.is_file()}
    require(repair.get('source_code_sha256') in available_sources,
            'Renderer implementation has no matching retained source')
    correction = repair.get('source_binding_correction')
    if correction is not None:
        require(isinstance(correction,dict), 'Invalid source binding correction')
        source_snapshot = resolve(correction['actual_loaded_source_snapshot'])
        check_hash(source_snapshot, repair['source_code_sha256'], 'actual loaded renderer snapshot')
        previous_path = receipt_path.with_name(receipt_path.stem+'.before_source_binding.json')
        previous = read(previous_path)
        require(previous.get('source_code_sha256') == correction.get('previous_recorded_hash'),
                'Previous renderer-source metadata not retained')
        expected_previous = dict(repair)
        expected_previous.pop('source_binding_correction',None)
        expected_previous['source_code_sha256'] = correction['previous_recorded_hash']
        require(previous == expected_previous, 'Source metadata correction changed other repair evidence')
    publications = [r for r in history if r.get('operation') == 'BEV_UNDERGROUND_PROJECTION_REPAIR'
                    and r.get('new_sha256') == entry['sha256']
                    and resolve(r.get('repair_receipt','')) == receipt_path
                    and r.get('previous', {}).get('case') == entry['case']
                    and r.get('previous', {}).get('method') == entry['method']]
    require(len(publications) == 1, 'No unique original-to-repaired publication binding')
    original = publications[0]['previous']
    require(original['sha256'] == repair['original_video_sha256'], 'Original video hash not bound to history')
    require(resolve(original['source_trial']) == folder
            and original['evidence_sha256'] == entry['evidence_sha256'],
            'Original evaluation payload bindings changed during display repair')
    require(isinstance(repair.get('camera_yuv420_sha256'), str) and len(repair['camera_yuv420_sha256']) == 64,
            'Missing original camera-plane hash')
    if recheck_pixels:
        decoded = decode_camera(video)
        require(decoded['decoded_frames'] == expected, 'Repaired decoded frame count mismatch')
        require(decoded['camera_yuv420_sha256'] == repair['camera_yuv420_sha256'],
                'Repaired camera YUV hash differs from original camera receipt')
        result['independent_camera_redecode'] = decoded
    result.update(status='REPAIR_FILE_RECEIPT_AND_CAMERA_VERIFIED' if recheck_pixels else 'REPAIR_RECEIPTS_VERIFIED_CAMERA_REDECODE_PENDING',
                  repaired=True, repair_receipt=str(receipt_path), repair_receipt_sha256=display['sha256'],
                  original_video_sha256=repair['original_video_sha256'],
                  hidden_body_frames=repair['hidden_body_frame_count'],
                  source_code_sha256=repair['source_code_sha256'],
                  renderer_source=available_sources[repair['source_code_sha256']],
                  source_binding_correction_verified=correction is not None)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--receipts-only', action='store_true',
                        help='Only bindings; cannot emit final fully verified PASS')
    parser.add_argument('--output', type=Path, default=REPAIRS/'verification.json')
    args = parser.parse_args()
    batch_path = REPAIRS/'batch_state.json'
    batch = read(batch_path); audit = read(AUDIT)
    affected = {r['key'] for r in audit['rows'] if r.get('hidden_xy_verified_actor_frames',0)>0}
    summary = dict(at=datetime.now().astimezone().isoformat(),
                   scope='READ_ONLY_PUBLISHED_VIDEO_AND_ORIGINAL_EVIDENCE_VERIFICATION',
                   status='INCOMPLETE', no_scene_safety_credit=True, batch_stage=batch.get('stage'),
                   batch_sha256=digest(batch_path), recorder_audit_sha256=digest(AUDIT),
                   expected_catalog_slots=42, expected_repaired_slots=len(affected),
                   entries=[], failed_items=[], camera_redecoded=not args.receipts_only)
    if batch.get('stage') != 'COMPLETE':
        summary['failed_items'].append(dict(key='batch',error='Repair batch is not COMPLETE'))
    if (batch.get('planned') != len(affected) or set(batch.get('completed',[])) != affected
            or len(batch.get('completed',[])) != len(affected) or batch.get('failed')):
        summary['failed_items'].append(dict(key='batch',error='Batch does not bind all audited affected slots'))
    with (CATALOG.parent/'catalog.lock').open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        manifest = read(CATALOG); summary['catalog_sha256'] = digest(CATALOG)
        entries = manifest['entries']; audit_rows = {r['key']:r for r in audit['rows']}
        try:
            require(len(entries) == 42 and set(entries) == set(audit_rows), 'Catalog must preserve all 42 audited slots')
            kinds = Counter(e['kind'] for e in entries.values())
            require(len(kinds) == 21 and set(kinds.values()) == {2}, 'Catalog must contain 21 kinds/two methods')
            directory = ROOT.parent/'录像'
            folders = {p.name:p for p in directory.iterdir() if p.is_dir()}
            require(set(folders) == set(kinds), 'Unexpected or missing canonical scene folders')
            for kind,folder in folders.items():
                require({p.name for p in folder.glob('*.mp4')} == {'无风险场.mp4','有风险场.mp4'},
                        'Expected exactly two canonical MP4s in '+kind)
            require(len(list(directory.rglob('*.mp4'))) == 42, 'Unexpected extra canonical MP4s')
        except Exception as error:
            summary['failed_items'].append(dict(key='catalog_structure',error=str(error)))
        history = [json.loads(line) for line in (CATALOG.parent/'publication_history.jsonl').open()]
        summary['publication_history_sha256'] = digest(CATALOG.parent/'publication_history.jsonl')
        for key,entry in entries.items():
            try:
                result = verify_entry(key, entry, audit_rows[key], history,
                                      recheck_pixels=not args.receipts_only)
                summary['entries'].append(result)
                print(key, result['status'], flush=True)
            except Exception as error:
                failure = dict(key=key,error=str(error))
                summary['failed_items'].append(failure)
                print(key, 'FAILED', str(error), flush=True)
        require(digest(CATALOG) == summary['catalog_sha256'], 'Catalog changed during verification')
    summary['verified_catalog_slots'] = len(summary['entries'])
    summary['verified_repaired_slots'] = sum(r.get('repaired') is True for r in summary['entries'])
    if not summary['failed_items'] and summary['verified_catalog_slots'] == 42 and summary['verified_repaired_slots'] == len(affected):
        summary['status'] = 'PASS_ALL_REPAIRED_VIDEOS_AND_ORIGINAL_EVIDENCE_VERIFIED' if not args.receipts_only else 'RECEIPT_BINDINGS_VERIFIED_CAMERA_REDECODE_PENDING'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(args.output)
    print(json.dumps({k:summary[k] for k in ('status','verified_catalog_slots','verified_repaired_slots','failed_items')},ensure_ascii=False))
    return 0 if summary['status'] == 'PASS_ALL_REPAIRED_VIDEOS_AND_ORIGINAL_EVIDENCE_VERIFIED' else 1


if __name__ == '__main__':
    sys.exit(main())
