#!/usr/bin/env bash
# Enforce one brand across every tracked path and blob. Gitlinks are checked by
# path here; their independently owned content is validated in their own repos.
set -euo pipefail

ROOT=${1:-$(cd "$(dirname "$0")/../.." && pwd)}
cd "${ROOT}"
exec python3 - <<'PY'
import os
from pathlib import Path
import subprocess
import sys

legacy = b'nex' + b'us'
errors = []

def check(label, name, data):
    if legacy in data.lower():
        errors.append(f'ERROR: {label} contains the legacy brand: {os.fsdecode(name)}')

entries = subprocess.check_output(['git', 'ls-files', '--stage', '-z']).split(b'\0')
with subprocess.Popen(['git', 'cat-file', '--batch'], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as blobs:
    for entry in filter(None, entries):
        metadata, name = entry.split(b'\t', 1)
        mode, oid, stage = metadata.split()
        check('tracked path', name, name)
        if mode == b'160000':
            continue
        blobs.stdin.write(oid + b'\n')
        blobs.stdin.flush()
        header = blobs.stdout.readline().split()
        if len(header) != 3 or header[:2] != [oid, b'blob']:
            sys.exit(f'ERROR: missing indexed blob: {os.fsdecode(name)}')
        check('tracked content', name, blobs.stdout.read(int(header[2])))
        if blobs.stdout.read(1) != b'\n':
            sys.exit(f'ERROR: incomplete indexed blob: {os.fsdecode(name)}')
        path = Path(os.fsdecode(name))
        if path.is_symlink():
            check('tracked symlink target', name, os.readlink(name))
        elif path.is_file():
            check('worktree content', name, path.read_bytes())
if blobs.returncode:
    sys.exit(blobs.returncode)
if errors:
    sys.exit('\n'.join(errors))
print('single-brand policy: tracked paths and content use Algeon')
PY
