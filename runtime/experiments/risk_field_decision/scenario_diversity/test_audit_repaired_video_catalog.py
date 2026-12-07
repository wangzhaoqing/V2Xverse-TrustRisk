"""Small CPU-only verifier tests; do not touch the canonical catalogue."""
import hashlib
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from .audit_repaired_video_catalog import decode_camera, check_hash, FFMPEG


class Tests(unittest.TestCase):
    def test_decoded_camera_hash_is_bound_to_exact_left_yuv_planes(self):
        with tempfile.TemporaryDirectory() as directory:
            video=Path(directory)/'pixels.mp4'
            frames=[];expected=hashlib.sha256()
            for index in range(2):
                y=np.arange(2000*720,dtype=np.uint8).reshape(720,2000)+index
                u=np.full((360,1000),79+index,dtype=np.uint8)
                v=np.full((360,1000),139-index,dtype=np.uint8)
                frames.append(y.tobytes()+u.tobytes()+v.tobytes())
                for plane in (y[:,:1280],u[:,:640],v[:,:640]):
                    expected.update(plane.tobytes())
            subprocess.run([FFMPEG,'-v','error','-y','-f','rawvideo','-pix_fmt','yuv420p',
                            '-s','2000x720','-r','20','-i','pipe:0','-an','-c:v','libx264',
                            '-crf','0','-threads','1','-pix_fmt','yuv420p',str(video)],
                           input=b''.join(frames),check=True)
            result=decode_camera(video)
            self.assertEqual(result['decoded_frames'],2)
            self.assertEqual(result['camera_yuv420_sha256'],expected.hexdigest())

    def test_corrupt_h264_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'corrupt.mp4'
            path.write_bytes(b'not a valid mp4')
            with self.assertRaisesRegex(ValueError,'decode error'):
                decode_camera(path)

    def test_changed_original_evidence_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'result.json';path.write_bytes(b'{"score":0}')
            original=hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(check_hash(path,original,'native result'),original)
            path.write_bytes(b'{"score":1}')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                check_hash(path,original,'native result')


if __name__=='__main__':
    unittest.main(verbosity=2)
