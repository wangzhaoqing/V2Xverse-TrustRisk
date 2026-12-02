"""Verify package bytes only; does not certify CARLA or scenario validity."""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root/'MANIFEST.sha256.json').read_text(encoding='utf8'))
    errors = []
    for name, expected in manifest.items():
        p = (root/name).resolve()
        if root not in p.parents:
            errors.append('Unsafe manifest path: '+name)
        elif not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            errors.append('Missing or changed: '+name)
    if errors:
        raise SystemExit('\n'.join(errors))
    print('Package file integrity OK (%d files); NOT CARLA validation.' % len(manifest))


if __name__ == '__main__':
    main()
